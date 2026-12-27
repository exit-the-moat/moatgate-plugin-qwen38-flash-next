# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next Adaptive Unified Serving Engine for 4x Blackhole p150a (q38/unified-best).

Unifies on ONE shared 1M-token blk4 paged KV + Lightning Indexer pool (Blk4PageManager):
  - Prefill (all depths 1k..256k+): 4-card Phase-4 Turbo Prefill (TPPrefillB: HV=12 GDN Turbo +
    SP4 HC/PLE + QSA Turbo SP4 + Native bf4_bf4 PfgMoE + Ring CCL), capturing KV + Indexer +
    GDN + PLE + 256-tok DFlash2 draft taps directly into Blk4PageManager physical pages.
  - Adaptive Decode Mode Switcher (ZERO KV page migration, ZERO re-prefill, 0 leaked pages):
      * Active streams 1 <= B <= df2_max_b (default MOATGATE_DF2_MAX_B=4, raises cleanly to 8/16):
        Unified MT / B4 Sparse DFlash2 (R=8, Batched BF8+HiFi2 Drafter).
      * Active streams B > df2_max_b (up to plain_max_b, default MOATGATE_PLAIN_MAX_B=32):
        Optimized Sparse Plain (R=1, Single-Wave QSA, Coalesced H2D, Fused HC2_M32_AG4).
  - Exact lossless per-stream state transfer on mode switches (GDN Phase-C0 Rank-K delta flush +
    conv_hist roll, QSA Lightning Indexer 4-row ring roll-forward, DevPLE cbuf + HostPLE hist).

Zero import side effects: call `fl_unified_profile.apply_q38_tp4_env()` or let `Qwen38AdaptiveEngine`
apply the certified profile before constructing `MeshCtx` / `TPModel`. Never imports `q4_presets`.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

CHUNK = 8192
KV_PAGE_TOKENS = 1024
PREFILL_BUCKETS = (512, 1024, 1536, 2048, 4096, 6144, 8192)
PREFILL_CHUNK_THRESH = 512


@dataclass
class AdaptiveStream:
    """State of a single active generation stream in Qwen38AdaptiveEngine."""

    sid: int
    prompt_ids: List[int]
    max_tokens: int
    stop_ids: set = field(default_factory=set)
    # Decoding state
    anchor_tok: int = 0
    gen_ids: List[int] = field(default_factory=list)
    finished: bool = False
    finish_reason: Optional[str] = None
    # Active engine slot assignment (-1 when unassigned)
    slot: int = -1
    # DFlash2 drafter context length for this stream
    drafter_L: int = 0
    # Cached prefill taps (only held transiently until loaded into drafter or discarded in plain)
    pending_taps: Optional[torch.Tensor] = None
    # Telemetry
    prefill_s: float = 0.0
    decode_start_t: float = 0.0
    df2_tokens: int = 0
    df2_cycles: int = 0
    plain_tokens: int = 0
    plain_steps: int = 0
    mode_switches: int = 0


# ---------------------------------------------------------------------------
# Exact Lossless State Transfer Helpers (GDN Turbo, QSA Ring, DevPLE, Drafter)
# ---------------------------------------------------------------------------

def flush_and_extract_gdn_slots(verify, slots: Sequence[int]) -> Dict[int, List[Tuple[List[torch.Tensor], List[torch.Tensor]]]]:
    """Extract committed per-slot GDN (base_rec, conv_hist3) across all GDN layers.

    Applies the exact hardware Phase-C0 Rank-K lazy-commit equation from `gdnq6c_bt_compute.cpp`:
      S_0 = D_tot * S_prev + K_mat[:kp].T @ (U_mat[:kp] * g[:kp, None])
      conv_hist3 = ch_in[item, kp * 512 : (kp + 3) * 512]
    Slices only `[min_slot .. max_slot]` on-device + uses on-device `ttnn.untilize` to avoid
    transferring/untilizing unused batch slots on CPU (>8x faster mode switches!).
    """
    import ttnn

    if not slots:
        return {}
    meta = verify.gdn_meta
    pp = int(meta.pp) & 1
    keeps_all = [int(meta.buf_h[0, b]) for b in range(verify.B)]
    b_lo = min(slots)
    b_hi = max(slots) + 1
    b_span = b_hi - b_lo
    need_dc = any(keeps_all[b] > 0 for b in slots)
    out: Dict[int, List[Tuple[List[torch.Tensor], List[torch.Tensor]]]] = {}

    for L, st in verify.gdn_turbo_st.items():
        Nv = st.Nv
        ch_t = st.conv_hist1 if pp else st.conv_hist0
        dc_t = st.delta_cache1 if pp else st.delta_cache0

        # Slice ONLY active slot span on device and untilize base_rec on Tensix cores!
        rec_sub = (
            ttnn.slice(st.base_rec, [b_lo, 0, 0, 0], [b_hi, Nv, 128, 128])
            if (b_lo > 0 or b_hi < verify.B)
            else st.base_rec
        )
        rec_rm = ttnn.untilize(rec_sub)
        if rec_sub is not st.base_rec:
            ttnn.deallocate(rec_sub)

        ch_w = int(ch_t.shape[-1])
        ch_sub = (
            ttnn.slice(ch_t, [b_lo * Nv, 0], [b_hi * Nv, ch_w])
            if (b_lo > 0 or b_hi < verify.B)
            else ch_t
        )
        dc_sub = None
        if need_dc:
            dc_sub = (
                ttnn.slice(dc_t, [b_lo * Nv, 0], [b_hi * Nv, 4128])
                if (b_lo > 0 or b_hi < verify.B)
                else dc_t
            )

        rec_dts = ttnn.get_device_tensors(rec_rm)
        ch_dts = ttnn.get_device_tensors(ch_sub)
        nd = len(rec_dts)

        rec_d = [ttnn.to_torch(dt).to(torch.bfloat16).reshape(b_span, Nv, 128, 128) for dt in rec_dts]
        ch_d = [ttnn.to_torch(dt).to(torch.bfloat16).reshape(b_span, Nv, ch_w) for dt in ch_dts]
        dc_d = (
            [ttnn.to_torch(dt).contiguous().view(torch.float32).reshape(b_span, Nv, 2064)
             for dt in ttnn.get_device_tensors(dc_sub)]
            if dc_sub is not None
            else None
        )

        ttnn.deallocate(rec_rm)
        if ch_sub is not ch_t:
            ttnn.deallocate(ch_sub)
        if dc_sub is not None and dc_sub is not dc_t:
            ttnn.deallocate(dc_sub)

        slot_states = []
        for b in slots:
            bi = b - b_lo
            kp = keeps_all[b]
            recs_b: List[torch.Tensor] = []
            convs_b: List[torch.Tensor] = []
            for d in range(nd):
                s_prev = rec_d[d][bi]  # [Nv, 128, 128] bf16
                if kp > 0:
                    dc = dc_d[d][bi]  # [Nv, 2064] fp32
                    k_mat = dc[:, :1024].reshape(Nv, 4, 2, 8, 16).permute(0, 3, 1, 2, 4).reshape(Nv, 8, 128)
                    u_mat = dc[:, 1024:2048].reshape(Nv, 4, 2, 8, 16).permute(0, 3, 1, 2, 4).reshape(Nv, 8, 128)
                    dec = dc[:, 2048:2056]  # [Nv, 8] fp32
                    g = torch.zeros((Nv, kp), dtype=torch.float32)
                    prod = torch.ones((Nv,), dtype=torch.float32)
                    for j in range(kp - 1, -1, -1):
                        g[:, j] = prod
                        prod = prod * dec[:, j]
                    d_tot = prod.view(Nv, 1, 1)
                    u_sc = u_mat[:, :kp, :] * g.unsqueeze(-1)
                    k_t = k_mat[:, :kp, :].transpose(1, 2)
                    s_new = (d_tot * s_prev.float() + torch.bmm(k_t, u_sc)).to(torch.bfloat16)
                else:
                    s_new = s_prev.clone()
                recs_b.append(s_new.unsqueeze(0).contiguous())
                c_off = kp * 512
                convs_b.append(ch_d[d][bi, :, c_off:c_off + 3 * 512].clone().contiguous())
            slot_states.append((recs_b, convs_b))
        out[L] = slot_states
    return out


def extract_prefill_gdn_state(mdl, gdn_b4: Dict[int, object]) -> Dict[int, Tuple[List[torch.Tensor], List[torch.Tensor]]]:
    """Extract session-0 prefilled GDN (rec_per_dev, conv3_per_dev) from `mdl.layers` into CS=1 format."""
    import ttnn
    import fl_gdnq5c

    out: Dict[int, Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
    for L, gch in gdn_b4.items():
        lay = mdl.layers[L]
        Nv, Nk = gch.Nv, gch.Nk
        RF = Nv // Nk
        KT0, VT0 = 4 * Nk, 8 * Nk

        r_dts = ttnn.get_device_tensors(lay["states"][0][0])
        nd = len(r_dts)
        recs_b = [ttnn.to_torch(d).to(torch.bfloat16).reshape(1, Nv, 128, 128).contiguous() for d in r_dts]

        auth = lay.get("auth", ["fused"])[0]
        if auth == "fast" and "fast" in lay:
            fs = lay["fast"][0]
            fused_per_dev = [
                torch.cat(
                    [ttnn.to_torch(ttnn.get_device_tensors(fs[k])[d_i]).to(torch.bfloat16).reshape(1, -1, 32)
                     for k in (1, 2, 3)],
                    dim=0,
                )
                for d_i in range(nd)
            ]
        else:
            f_dts = ttnn.get_device_tensors(lay["states"][0][1])
            fused_per_dev = [ttnn.to_torch(d).to(torch.bfloat16).reshape(3, -1, 32) for d in f_dts]

        convs_b: List[torch.Tensor] = []
        for d in range(nd):
            f_h = fused_per_dev[d]
            c_out = torch.zeros(Nv, 3 * 512, dtype=torch.bfloat16)
            for hv in range(Nv):
                hk = hv // RF
                for m in range(3):
                    tile16 = torch.zeros(16, 32, dtype=torch.bfloat16)
                    tile16[0:4] = f_h[m, 4 * hk:4 * hk + 4]
                    tile16[4:8] = f_h[m, KT0 + 4 * hk:KT0 + 4 * hk + 4]
                    tile16[8:12] = f_h[m, VT0 + 4 * hv:VT0 + 4 * hv + 4]
                    c_out[hv, m * 512:(m + 1) * 512] = fl_gdnq5c._pack_faces01(tile16)
            convs_b.append(c_out.contiguous())
        out[L] = (recs_b, convs_b)
    return out


def install_gdn_slots(
    verify,
    dst_slots: Sequence[int],
    states_by_layer: Dict[int, List[Tuple[List[torch.Tensor], List[torch.Tensor]]]],
    reset_all: bool = False,
) -> None:
    """Install committed per-slot GDN (rec, conv3) into `verify` with on-device tilize & zero-D2H splice!

    - Uploads ONLY the contiguous updated slot span as ROW_MAJOR (zero CPU tilization!) and tilizes
      on Blackhole Tensix cores, then splices in-place into `base_rec` and `conv_hist[pp]` via
      `ttnn.slice` + `ttnn.concat` + `ttnn.copy` (preserves fixed trace DRAM buffer addresses!).
    - Preserves `pp` and `meta[other_b]` for all untouched slots when `reset_all=False`!
    """
    import ttnn

    if not dst_slots and not reset_all:
        return
    meta = verify.gdn_meta
    if reset_all:
        meta.pp = 0
        meta.buf_h.zero_()
    pp = int(meta.pp) & 1

    # Group contiguous updates (common case: single slot [b] or compacted [0..k-1])
    if dst_slots:
        b_lo = min(dst_slots)
        b_hi = max(dst_slots) + 1
        contiguous = (len(dst_slots) == (b_hi - b_lo)) and (len(set(dst_slots)) == len(dst_slots))
    else:
        b_lo = b_hi = 0
        contiguous = True

    DRAM = ttnn.DRAM_MEMORY_CONFIG
    RM = ttnn.ROW_MAJOR_LAYOUT

    for L, st in verify.gdn_turbo_st.items():
        Nv = st.Nv
        rec_dts = ttnn.get_device_tensors(st.base_rec)
        ch_t = st.conv_hist1 if pp else st.conv_hist0
        ch_w = int(ch_t.shape[-1])
        nd = len(rec_dts)
        mm = ttnn.ReplicateTensorToMesh(verify.dev) if nd == 1 else ttnn.ShardTensorToMesh(verify.dev, dim=0)
        slot_list = states_by_layer.get(L, [])

        if contiguous and dst_slots:
            span = b_hi - b_lo
            slot_map = {b: idx for idx, b in enumerate(dst_slots)}
            rec_bufs = [torch.zeros(span, Nv, 128, 128, dtype=torch.bfloat16) for _ in range(nd)]
            ch_bufs = [torch.zeros(span, Nv, ch_w, dtype=torch.bfloat16) for _ in range(nd)]
            for bi in range(span):
                recs_b, convs_b = slot_list[slot_map[b_lo + bi]]
                for d in range(nd):
                    rec_bufs[d][bi].copy_(recs_b[d].reshape(Nv, 128, 128))
                    ch_bufs[d][bi, :, :3 * 512].copy_(convs_b[d])

            r_cat = rec_bufs[0] if nd == 1 else torch.cat(rec_bufs, dim=0)
            c_cat = (
                ch_bufs[0].reshape(span * Nv, ch_w)
                if nd == 1
                else torch.cat([c.reshape(span * Nv, ch_w) for c in ch_bufs], dim=0)
            )
            r_rm_dev = ttnn.from_torch(r_cat.contiguous(), dtype=ttnn.bfloat16, layout=RM, device=verify.dev, memory_config=DRAM, mesh_mapper=mm)
            r_tile_dev = ttnn.tilize(r_rm_dev)
            ttnn.deallocate(r_rm_dev)

            c_rm_dev = ttnn.from_torch(c_cat.contiguous(), dtype=ttnn.bfloat16, layout=RM, device=verify.dev, memory_config=DRAM, mesh_mapper=mm)

            if span == verify.B:
                ttnn.copy(r_tile_dev, st.base_rec)
                ttnn.copy(c_rm_dev, ch_t)
                ttnn.deallocate(r_tile_dev)
                ttnn.deallocate(c_rm_dev)
            else:
                r_parts = []
                c_parts = []
                r_tmps = [r_tile_dev]
                c_tmps = [c_rm_dev]
                if b_lo > 0:
                    rp0 = ttnn.slice(st.base_rec, [0, 0, 0, 0], [b_lo, Nv, 128, 128])
                    cp0 = ttnn.slice(ch_t, [0, 0], [b_lo * Nv, ch_w])
                    r_parts.append(rp0); r_tmps.append(rp0)
                    c_parts.append(cp0); c_tmps.append(cp0)
                r_parts.append(r_tile_dev)
                c_parts.append(c_rm_dev)
                if b_hi < verify.B:
                    rp1 = ttnn.slice(st.base_rec, [b_hi, 0, 0, 0], [verify.B, Nv, 128, 128])
                    cp1 = ttnn.slice(ch_t, [b_hi * Nv, 0], [verify.B * Nv, ch_w])
                    r_parts.append(rp1); r_tmps.append(rp1)
                    c_parts.append(cp1); c_tmps.append(cp1)
                r_full = ttnn.concat(r_parts, dim=0)
                c_full = ttnn.concat(c_parts, dim=0)
                ttnn.copy(r_full, st.base_rec)
                ttnn.copy(c_full, ch_t)
                ttnn.deallocate(r_full)
                ttnn.deallocate(c_full)
                for t in r_tmps:
                    ttnn.deallocate(t)
                for t in c_tmps:
                    ttnn.deallocate(t)
        else:
            # General fallback for non-contiguous multi-slot updates (or empty reset_all)
            if reset_all:
                rec_bufs = [torch.zeros(verify.B, Nv, 128, 128, dtype=torch.bfloat16) for _ in range(nd)]
                ch_bufs = [torch.zeros(verify.B, Nv, ch_w, dtype=torch.bfloat16) for _ in range(nd)]
            else:
                rec_rm = ttnn.untilize(st.base_rec)
                rec_bufs = [ttnn.to_torch(dt).to(torch.bfloat16).reshape(verify.B, Nv, 128, 128) for dt in ttnn.get_device_tensors(rec_rm)]
                ttnn.deallocate(rec_rm)
                ch_bufs = [ttnn.to_torch(dt).to(torch.bfloat16).reshape(verify.B, Nv, ch_w) for dt in ttnn.get_device_tensors(ch_t)]

            for idx, b in enumerate(dst_slots):
                recs_b, convs_b = slot_list[idx]
                for d in range(nd):
                    rec_bufs[d][b].copy_(recs_b[d].reshape(Nv, 128, 128))
                    ch_bufs[d][b, :, :3 * 512].copy_(convs_b[d])

            r_cat = rec_bufs[0] if nd == 1 else torch.cat(rec_bufs, dim=0)
            c_cat = (
                ch_bufs[0].reshape(verify.B * Nv, ch_w)
                if nd == 1
                else torch.cat([c.reshape(verify.B * Nv, ch_w) for c in ch_bufs], dim=0)
            )
            r_rm_dev = ttnn.from_torch(r_cat.contiguous(), dtype=ttnn.bfloat16, layout=RM, device=verify.dev, memory_config=DRAM, mesh_mapper=mm)
            r_tile_dev = ttnn.tilize(r_rm_dev)
            ttnn.copy(r_tile_dev, st.base_rec)
            ttnn.deallocate(r_rm_dev)
            ttnn.deallocate(r_tile_dev)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(c_cat.contiguous(), dtype=ttnn.bfloat16, layout=RM, mesh_mapper=mm),
                ch_t,
            )

    for b in dst_slots:
        meta.buf_h[0, b] = 0
    meta.buf_h[0, 64] = pp
    meta._upload()


def extract_qsa_ring_slots(
    verify,
    slots: Sequence[int],
    seq_lens: Sequence[int],
) -> Dict[int, List[torch.Tensor]]:
    """Extract committed 4-row QSA Lightning Indexer ring [4, 128] bf16 per slot across all QSA layers.

    Applies exact `prev_keep` roll-forward matching `qsa_idx_ring_pack_mt_dm.cpp` lines 171-180.
    """
    import ttnn

    if not slots:
        return {}
    prev_keeps = list(verify.sparse_step._prev_keeps)
    out: Dict[int, List[torch.Tensor]] = {}
    for L, qs in verify.qsa_sparse.items():
        stride = qs.ring_stride  # 4 + R
        r_full = ttnn.to_torch(ttnn.get_device_tensors(qs.ring_all)[0]).to(torch.bfloat16).reshape(qs.B, stride, 128)
        slot_rings = []
        for b, p0_now in zip(slots, seq_lens):
            ring = r_full[b, :4, :].clone()
            pk = int(prev_keeps[b])
            if 0 < pk <= qs.R and p0_now >= pk:
                prev_p0 = p0_now - pk
                last_ki = r_full[b, 4:4 + qs.R, :]
                for j in range(pk):
                    ring[(prev_p0 + j) & 3].copy_(last_ki[j])
            slot_rings.append(ring.contiguous())
        out[L] = slot_rings
    return out


def install_qsa_ring_slots(
    verify,
    dst_slots: Sequence[int],
    rings_by_layer: Optional[Dict[int, List[torch.Tensor]]] = None,
    reset_all: bool = False,
) -> None:
    """Install committed 4-row QSA Lightning Indexer rings into `verify` without disturbing other active slots."""
    import ttnn

    if not dst_slots and not reset_all:
        return
    if reset_all:
        verify.sparse_step.reset_ring_history()

    for L, qs in verify.qsa_sparse.items():
        stride = qs.ring_stride
        if reset_all:
            r_full = torch.zeros((qs.B, stride, 128), dtype=torch.bfloat16)
        else:
            r_full = ttnn.to_torch(ttnn.get_device_tensors(qs.ring_all)[0]).to(torch.bfloat16).reshape(qs.B, stride, 128)

        layer_rings = rings_by_layer.get(L) if rings_by_layer is not None else None
        for idx, b in enumerate(dst_slots):
            r_full[b].zero_()
            if layer_rings is not None:
                r_full[b, :4, :].copy_(layer_rings[idx])

        src = ttnn.from_torch(
            r_full.reshape(1, 1, qs.B * stride, 128).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=qs._rep,
        )
        ttnn.copy_host_to_device_tensor(src, qs.ring_all)

    for b in dst_slots:
        verify.sparse_step._prev_keeps[b] = 0


def extract_ple_slots(verify, slots: Sequence[int]) -> List[Tuple[List[int], torch.Tensor]]:
    """Extract committed (HostPLE.hist, flat9[9, HC * H] bf16) for each slot.

    Supports both DevPLE layouts:
      - `DF2BatchVerifyB4` / `TP4PlainBatchVerify`: `_ple_cbuf` shape `[B, HC, 32, H]`
      - `DF2BatchVerifyMT` (B>=8):                  `_ple_cbuf` shape `[1, B, 32, HC * H]`
    Always normalizes to canonical `[9, HC * H]` bf16 so any engine pair transfers seamlessly!
    """
    import ttnn
    from flash_card import H, HC

    if verify.ple_layer <= 0 or not slots:
        return []
    cb_all = None
    is_mt_ple = False
    if verify.dev_ple and getattr(verify, "_ple_cbuf", None) is not None:
        cb_all = ttnn.to_torch(ttnn.get_device_tensors(verify._ple_cbuf)[0]).to(torch.bfloat16)
        is_mt_ple = (int(cb_all.shape[-1]) == HC * H)
    res = []
    for b in slots:
        hist = list(verify.ples[b].hist)
        if cb_all is not None:
            if is_mt_ple:
                flat9 = cb_all[0, b, :9, :].clone().contiguous()  # [9, HC * H]
            else:
                flat9 = cb_all[b, :, :9, :].permute(1, 0, 2).reshape(9, HC * H).clone().contiguous()
        else:
            flat9 = verify.ples[b].cbuf.reshape(9, HC * H).to(torch.bfloat16).clone().contiguous()
        res.append((hist, flat9))
    return res


def install_ple_slots(
    verify,
    dst_slots: Sequence[int],
    ple_states: Sequence[Tuple[List[int], torch.Tensor]],
    reset_all: bool = False,
) -> None:
    """Install committed (HostPLE.hist, cbuf) into `verify` without disturbing other active slots.

    Handles both DevPLE layouts (`[B, HC, 32, H]` on B4/Plain and `[1, B, 32, HC * H]` on MT)
    and accepts canonical `[9, HC * H]` or `[HC, 32, H]` inputs.
    """
    import ttnn
    from flash_card import H, HC

    if verify.ple_layer <= 0 or (not dst_slots and not reset_all):
        return
    has_dev_cbuf = bool(verify.dev_ple and getattr(verify, "_ple_cbuf", None) is not None)
    is_mt_ple = has_dev_cbuf and (int(verify._ple_cbuf.shape[-1]) == HC * H)

    if reset_all:
        for p in verify.ples:
            p.reset()
        if has_dev_cbuf:
            cb_all = (
                torch.zeros((1, verify.B, 32, HC * H), dtype=torch.bfloat16)
                if is_mt_ple
                else torch.zeros((verify.B, HC, 32, H), dtype=torch.bfloat16)
            )
        else:
            cb_all = None
    else:
        cb_all = (
            ttnn.to_torch(ttnn.get_device_tensors(verify._ple_cbuf)[0]).to(torch.bfloat16).clone()
            if has_dev_cbuf
            else None
        )

    for idx, b in enumerate(dst_slots):
        hist, cb = ple_states[idx]
        verify.ples[b].hist = list(hist)
        if cb.dim() == 3 and cb.shape[0] == HC and cb.shape[1] == 32:
            flat9 = cb[:, :9, :].permute(1, 0, 2).reshape(9, HC * H).to(torch.bfloat16)
        else:
            flat9 = cb.reshape(9, HC * H).to(torch.bfloat16)
        verify.ples[b].cbuf.copy_(flat9.to(verify.ples[b].cbuf.dtype))
        if cb_all is not None:
            if is_mt_ple:
                cb_all[0, b].zero_()
                cb_all[0, b, :9, :].copy_(flat9)
            else:
                cb_all[b].zero_()
                cb_all[b, :, :9, :].copy_(flat9.view(9, HC, H).permute(1, 0, 2))

    if cb_all is not None:
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(cb_all.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=verify._rep),
            verify._ple_cbuf,
        )


def install_drafter_slot_taps(drafter, dst_slot: int, taps_h: Optional[torch.Tensor]) -> int:
    """Install a single stream's prefill taps [1, 1, P_taps, 5*H] into `drafter.kv_buf[layer][0/1][dst_slot]`.

    Returns the installed context length `P_taps` (0 if `taps_h` is None or empty).
    Leaves all other slots in `drafter.kv_buf` untouched!
    """
    import ttnn
    from flash_card import H

    if taps_h is None or int(taps_h.shape[2]) <= 0:
        return 0
    P = min(int(taps_h.shape[2]), int(drafter.maxc))
    t_pad = torch.zeros(1, 1, drafter.maxc, 5 * H, dtype=torch.bfloat16)
    t_pad[:, :, :P] = taps_h.to(torch.bfloat16)[:, :, -P:]
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(t_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=drafter._rep),
        drafter._taps_full,
    )
    kvs = drafter.dft.build_ctx_kv_one(drafter._taps_full, drafter._cos_c, drafter._sin_c)
    for i in range(len(drafter.kv_buf)):
        k_all = ttnn.to_torch(ttnn.get_device_tensors(drafter.kv_buf[i][0])[0]).to(torch.bfloat16).clone()
        v_all = ttnn.to_torch(ttnn.get_device_tensors(drafter.kv_buf[i][1])[0]).to(torch.bfloat16).clone()
        k_one = ttnn.to_torch(ttnn.get_device_tensors(kvs[i][0])[0]).to(torch.bfloat16)[:, :, :drafter.maxc]
        v_one = ttnn.to_torch(ttnn.get_device_tensors(kvs[i][1])[0]).to(torch.bfloat16)[:, :, :drafter.maxc]
        k_all[dst_slot:dst_slot + 1, :, :drafter.maxc].copy_(k_one)
        v_all[dst_slot:dst_slot + 1, :, :drafter.maxc].copy_(v_one)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(k_all.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=drafter._rep),
            drafter.kv_buf[i][0],
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(v_all.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=drafter._rep),
            drafter.kv_buf[i][1],
        )
    del kvs
    ttnn.synchronize_device(drafter.dev)
    return P


# ---------------------------------------------------------------------------
# Main Adaptive Engine
# ---------------------------------------------------------------------------

class Qwen38AdaptiveEngine:
    """Self-contained Qwen3.8-Flash-Next Adaptive Serving Engine on 4x Blackhole p150a.

    - Shared 1M-token blk4 paged KV pool (`Blk4PageManager`) + Lightning Indexer at ALL depths.
    - 4-card Phase-4 Turbo Prefill (`TPPrefillB`) capturing KV + Indexer + GDN + PLE + 256-tok DFlash2 taps.
    - Zero-KV-migration adaptive decode switching:
        * `1 <= active_streams <= df2_max_b`: Unified MT / B4 Sparse DFlash2 (R=8 + Batched BF8 Drafter)
        * `active_streams > df2_max_b`:       Optimized Sparse Plain (R=1, Single-Wave QSA, Coalesced H2D, HC2_M32_AG4)
    """

    def __init__(
        self,
        df2_max_b: Optional[int] = None,
        plain_max_b: Optional[int] = None,
        max_ctx: str | int = "auto",
        max_ctx_cap: int = 1_048_576,
        headroom_gb: float = 3.2,
        trace_mb: Optional[int] = None,
        df2_ckpt: Optional[str] = None,
        df2_maxc: int = 768,
        seed_tail_n: int = 256,
        warm_prefill_buckets: Sequence[int] = PREFILL_BUCKETS,
        apply_profile: bool = True,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._log = log_fn or (lambda msg: print(f"[adaptive] {msg}", flush=True))

        # Apply certified q38/unified-best profile BEFORE importing flash_tp/ttnn modules!
        if apply_profile:
            import fl_unified_profile
            fl_unified_profile.apply_q38_tp4_env(enable_df2=True, override=False)

        self.df2_max_b = int(df2_max_b if df2_max_b is not None else os.environ.get("MOATGATE_DF2_MAX_B", "4"))
        self.plain_max_b = int(plain_max_b if plain_max_b is not None else os.environ.get("MOATGATE_PLAIN_MAX_B", "32"))
        assert self.df2_max_b in (1, 2, 4, 8, 12, 16), f"Unsupported df2_max_b={self.df2_max_b} (use 4, 8, 12, or 16)"
        assert 1 <= self.plain_max_b <= 32, f"Unsupported plain_max_b={self.plain_max_b} (must be 1..32)"
        assert self.plain_max_b >= self.df2_max_b, f"plain_max_b ({self.plain_max_b}) < df2_max_b ({self.df2_max_b})"

        self.df2_eng_b = 4 if self.df2_max_b <= 4 else self.df2_max_b
        self.df2_maxc = int(df2_maxc)
        self.seed_tail_n = min(int(seed_tail_n), self.df2_maxc - 64)
        self.trace_mb = int(trace_mb if trace_mb is not None else os.environ.get("TRACE_MB", "160"))
        self.df2_ckpt = df2_ckpt or os.environ.get("Q4_DF2_CKPT", "/models/df2/model.safetensors")

        t0 = time.perf_counter()
        import ttnn
        import flash_cfg as C_
        import flash_tp as ft
        from flash_tp_dec import TPDecoder
        from flash_tp_moe2 import TPPrefillB
        import fl_qsa_sparse_batch as qsp
        import fl_long_bf8_hooks
        from df2_fast_batch import FastDFlash2BatchRunner
        from tp4_plain_batch import TP4PlainBatchVerify

        self._ttnn = ttnn
        self._C = C_
        self._fl_long_bf8_hooks = fl_long_bf8_hooks
        self.eos_ids = {int(x) for x in C_.STOP if x is not None}

        self._log(
            f"Initializing Qwen38AdaptiveEngine ND={C_.ND} df2_max_b={self.df2_max_b} (eng_B={self.df2_eng_b}) "
            f"plain_max_b={self.plain_max_b} max_ctx={max_ctx} cap={max_ctx_cap} trace_mb={self.trace_mb}..."
        )
        self.mc = ft.MeshCtx(trace_mb=self.trace_mb)
        self.dev = self.mc.mesh
        self.m = ft.TPModel(self.mc, sessions=1, max_ctx=0, kv_fmt="bf16", chunk=CHUNK, counts=None)
        self.dec1 = TPDecoder(self.m)

        # Allocate deferred shared blk4 KV + Lightning Indexer stores BEFORE building QSASparseVerifyBatch!
        # Reserve extra headroom for DF2 + Drafter + Plain GDN/PLE persistent buffers when auto-sizing KV.
        auto_kv = str(max_ctx).strip().lower() in ("", "auto", "0")
        eff_headroom_gb = float(headroom_gb) + (0.03 * self.plain_max_b + 0.6 if auto_kv else 0.0)
        kv_info = self.m.alloc_long_kv(
            max_ctx=max_ctx,
            chunk=CHUNK,
            headroom_gb=eff_headroom_gb,
            max_cap=max_ctx_cap,
            steps_to_refresh=[self.dec1.st],
        )
        self.max_ctx = int(kv_info["max_ctx"])
        self.dram_total_gb = round(kv_info["total_gb"], 2)
        self.headroom_gb = round(kv_info["headroom_gb"], 2)
        self.num_pages = max(1, self.max_ctx // KV_PAGE_TOKENS)

        # Verify Lightning Indexer is active on EVERY QSA layer
        self.qsa_layers = [L for L, lay in enumerate(self.m.layers) if lay["type"] == "full_attention"]
        for L in self.qsa_layers:
            lb = getattr(self.m.layers[L]["mix"], "_long_bf8", None)
            assert lb is not None and lb.layout == "blk4", f"Layer {L}: expected blk4 LongBF8Backend"
            assert lb.has_idx_mod and lb.idx_store is not None, f"Layer {L}: Lightning Indexer (IdxStoreBF8) missing!"
        self.lightning_indexer_enabled = True

        # Shared 1M-token blk4 paged KV manager (shared across Prefill, DF2, and Plain!)
        self.sparse_mgr = qsp.Blk4PageManager(
            num_pages=self.num_pages,
            max_sessions=self.plain_max_b + self.df2_eng_b + 8,
            protected_prefix_pages=0,
        )
        fl_long_bf8_hooks.set_model_page_table(self.m, list(range(self.num_pages)))

        # Phase-4 Turbo Prefill engine (sharing pool.native_w -> zero extra expert DRAM!)
        for pool in self.m.pools:
            if pool is not None and not hasattr(pool, "gu"):
                _iloc = C_.I // getattr(pool, "tp_moe", 1)
                pool.gu = SimpleNamespace(K=C_.H, N=2 * _iloc)
                pool.dn = SimpleNamespace(K=_iloc, N=C_.H)
        self.pf = TPPrefillB(self.m)
        if hasattr(self.pf, "dm") and hasattr(self.pf.dm, "_native_w"):
            for L, pool in enumerate(self.m.pools):
                if pool is not None and hasattr(pool, "native_w"):
                    self.pf.dm._native_w[L] = pool.native_w

        # Adaptive Decode Engines (sharing self.sparse_mgr + self.m._long_bf8 KV/Idx DRAM!)
        if self.df2_eng_b <= 4:
            from df2_batched_b4 import DF2BatchVerifyB4
            self.df2_ver = DF2BatchVerifyB4(
                self.m, self.dec1.lmh_ink, None, None,
                B=self.df2_eng_b, R=8, gdn_hifi2=True, sparse_mgr=self.sparse_mgr,
            )
        else:
            from df2_verify_mt import DF2BatchVerifyMT
            self.df2_ver = DF2BatchVerifyMT(
                self.m, self.dec1.lmh_ink, sparse_mgr=self.sparse_mgr,
                pfg_moe=self.pf.dm if self.df2_eng_b >= 12 else None,
                B=self.df2_eng_b, R=8, gdn_hifi2=True,
            )

        self.drafter = FastDFlash2BatchRunner(
            self.dev, self.dec1.lmh_ink, vocab_real=C_.VOCAB,
            B=self.df2_eng_b, ckpt_path=self.df2_ckpt, maxc=self.df2_maxc, mc=self.mc,
        )

        self.plain_ver = TP4PlainBatchVerify(
            self.m, self.dec1.lmh_ink, None, None,
            B=self.plain_max_b, R=1, gdn_hifi2=True, sparse_mgr=self.sparse_mgr,
        )

        # Pre-trace Phase-4 Prefill warmup (allocates persistent prefill caches BEFORE decode traces!)
        self._warm_prefill(warm_prefill_buckets)

        # Warmup & capture traces for DF2, Drafter, and Plain!
        self._log("Warming up & capturing traced decode graphs (DF2 + Drafter + Plain)...")
        self.df2_ver.warmup_and_capture(sample_tok=100)
        self.drafter.warmup_and_capture(tap_bufs=self.df2_ver.tap_bufs, emb_table=self.m.embed)
        self.plain_ver.warmup_and_capture(sample_tok=100)

        # Ensure warmup left zero leaked sessions/pages in Blk4PageManager
        self._cleanup_warmup_sessions()
        self.sparse_mgr.check_invariants()
        self.m.reset(0)
        ttnn.synchronize_device(self.dev)

        # Runtime scheduler state
        self._next_sid = 1
        self._streams: Dict[int, AdaptiveStream] = {}
        self._active_mode: str = "idle"  # "idle" | "df2" | "plain"
        self._dummy_sids: List[int] = []  # temporary scratch sessions for padding slots (freed when idle)

        # Engine-wide telemetry
        self.total_mode_switches = 0
        self.total_df2_to_plain = 0
        self.total_plain_to_df2 = 0
        self.total_df2_tokens = 0
        self.total_df2_cycles = 0
        self.total_plain_tokens = 0
        self.total_plain_steps = 0
        self.total_prefill_tokens = 0
        self.total_prefill_s = 0.0

        self.dram_gb = round(self.m._dram(), 2)
        self.load_s = round(time.perf_counter() - t0, 1)
        self.ready = True
        self._log(
            f"READY in {self.load_s}s | MAX_CTX={self.max_ctx} ({self.num_pages}x{KV_PAGE_TOKENS}t pages) | "
            f"LightningIndexer=ON ({len(self.qsa_layers)} QSA layers) | "
            f"DF2(B<={self.df2_max_b}) / Plain(B<={self.plain_max_b}) | "
            f"DRAM={self.dram_gb}/{self.dram_total_gb} GiB/card"
        )

    def _warm_prefill(self, buckets: Sequence[int]) -> None:
        ttnn = self._ttnn
        C_ = self._C
        if not buckets:
            return
        t_pw = time.perf_counter()
        self._log(f"Running pre-trace Phase-4 Turbo Prefill warmup for buckets {list(buckets)}...")
        if C_.ND > 1:
            for c_b in (32,) + tuple(buckets):
                z = ttnn.zeros([1, 1, c_b, C_.H], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
                o = self.mc.allreduce(z)
                ttnn.deallocate(z)
                ttnn.deallocate(o)
            if C_.ND in (2, 4) and os.environ.get("PFL_SP_HC", "0") == "1":
                for c_b in (b for b in buckets if b >= 4096):
                    for shp_rs, shp_ag in (([1, 1, c_b, C_.H], [1, 1, c_b // C_.ND, C_.H]),):
                        z = ttnn.zeros(shp_rs, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
                        o = self.mc.reduce_scatter_seq(z)
                        ttnn.deallocate(z); ttnn.deallocate(o)
                        z = ttnn.zeros(shp_ag, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
                        o = self.mc.allgather_seq(z)
                        ttnn.deallocate(z); ttnn.deallocate(o)
                    z = ttnn.zeros([1, C_.HC, c_b, C_.H], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
                    o = self.mc.shard_h_seq(z)
                    ttnn.deallocate(z); ttnn.deallocate(o)
                for shp in ([1, 1, 32, C_.H], [1, C_.HC, 32, C_.H]):
                    z = ttnn.zeros(shp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
                    o = self.mc.allgather_seq(z)
                    ttnn.deallocate(z); ttnn.deallocate(o)
            ttnn.synchronize_device(self.dev)

        # Warm identity page table
        self._fl_long_bf8_hooks.set_model_page_table(self.m, list(range(self.num_pages)))
        for c_b in buckets:
            self.m.reset(0)
            self.pf.arm_tail_taps(min(c_b, self.seed_tail_n))
            self.pf.prefill(0, 0, [100] * c_b, c_b)
            taps, _, _ = self.pf.take_prefill_taps()
            if taps is not None:
                for t in taps:
                    ttnn.deallocate(t)
        # Warm sparse >8k chunk if CHUNK in buckets and enough pages exist
        if CHUNK in buckets and self.num_pages >= 16:
            self.m.reset(0)
            self.pf.prefill(0, 0, [100] * CHUNK, CHUNK)
            self.pf.arm_tail_taps(self.seed_tail_n)
            self.pf.prefill(0, CHUNK, [100] * CHUNK, CHUNK)
            taps, _, _ = self.pf.take_prefill_taps()
            if taps is not None:
                for t in taps:
                    ttnn.deallocate(t)
        self.m.reset(0)
        ttnn.synchronize_device(self.dev)
        self._log(f"Prefill warmup complete in {time.perf_counter() - t_pw:.1f}s")

    def _cleanup_warmup_sessions(self) -> None:
        for sid in list(self.sparse_mgr.sessions.keys()):
            st = self.sparse_mgr.sessions[sid]
            if st.spec_extra_pages:
                self.sparse_mgr.commit_step([sid], [0])
            self.sparse_mgr.free_session(sid)

    # ------------------------------------------------------------------
    # Properties & Telemetry
    # ------------------------------------------------------------------

    @property
    def active_mode(self) -> str:
        return self._active_mode

    @property
    def active_count(self) -> int:
        return len(self._streams)

    @property
    def active_sids(self) -> List[int]:
        return sorted(self._streams.keys())

    def get_stream(self, sid: int) -> AdaptiveStream:
        return self._streams[sid]

    def get_session_pages(self, sid: int) -> List[int]:
        """Return physical 1024-token page IDs currently owned by `sid` in Blk4PageManager."""
        return list(self.sparse_mgr.sessions[sid].pages)

    def stats(self) -> dict:
        return {
            "engine": "q38_adaptive",
            "ready": self.ready,
            "active_mode": self._active_mode,
            "active_streams": len(self._streams),
            "df2_max_b": self.df2_max_b,
            "df2_eng_b": self.df2_eng_b,
            "plain_max_b": self.plain_max_b,
            "max_ctx": self.max_ctx,
            "lightning_indexer": self.lightning_indexer_enabled,
            "qsa_layers": len(self.qsa_layers),
            "kv_pages_total": self.sparse_mgr.num_pages,
            "kv_pages_active": self.sparse_mgr.num_active_pages,
            "kv_pages_free": self.sparse_mgr.num_free_pages,
            "kv_pages_peak": self.sparse_mgr.peak_active_pages,
            "mode_switches": self.total_mode_switches,
            "df2_to_plain_switches": self.total_df2_to_plain,
            "plain_to_df2_switches": self.total_plain_to_df2,
            "df2_tokens": self.total_df2_tokens,
            "df2_cycles": self.total_df2_cycles,
            "df2_mean_al": round(self.total_df2_tokens / max(1, self.total_df2_cycles), 2),
            "plain_tokens": self.total_plain_tokens,
            "plain_steps": self.total_plain_steps,
            "prefill_tokens": self.total_prefill_tokens,
            "prefill_s": round(self.total_prefill_s, 3),
            "dram_gb_per_card": self.dram_gb,
            "dram_total_gb": self.dram_total_gb,
            "load_s": self.load_s,
        }

    # ------------------------------------------------------------------
    # Internal Slot & Dummy Session Management (Zero KV Leaks!)
    # ------------------------------------------------------------------

    def _current_verify(self):
        if self._active_mode == "df2":
            return self.df2_ver
        if self._active_mode == "plain":
            return self.plain_ver
        return None

    def _ensure_dummy_sessions(self, need: int) -> List[int]:
        """Ensure at least `need` empty scratch sessions exist in `sparse_mgr` (zero pages held between steps)."""
        while len(self._dummy_sids) < need:
            dsid = -1 - len(self._dummy_sids)
            if dsid not in self.sparse_mgr.sessions:
                self.sparse_mgr.create_empty_session(dsid)
            self._dummy_sids.append(dsid)
        return self._dummy_sids[:need]

    def _release_all_dummy_sessions(self) -> None:
        for dsid in self._dummy_sids:
            if dsid in self.sparse_mgr.sessions:
                st = self.sparse_mgr.sessions[dsid]
                if st.spec_extra_pages:
                    self.sparse_mgr.commit_step([dsid], [0])
                self.sparse_mgr.free_session(dsid)
        self._dummy_sids.clear()

    def _free_slots(self, cap: int) -> List[int]:
        used = {s.slot for s in self._streams.values() if s.slot >= 0}
        return [b for b in range(cap) if b not in used]

    # ------------------------------------------------------------------
    # Mode Switcher (ZERO KV Page Migration, ZERO Re-Prefill!)
    # ------------------------------------------------------------------

    def _switch_mode(self, target_mode: str) -> None:
        """Losslessly switch all active streams between 'df2' and 'plain' on the SAME Blk4PageManager!

        KV + Indexer pages in LongKVStoreBF8 / IdxStoreBF8 are NOT copied or re-prefilled!
        Only tiny recurrent/ring states (GDN base_rec+conv, QSA 4-row ring, DevPLE cbuf) transfer!
        """
        assert target_mode in ("idle", "df2", "plain"), target_mode
        if target_mode == self._active_mode:
            return

        if target_mode == "idle":
            assert len(self._streams) == 0, "Cannot switch to idle with active streams"
            self._release_all_dummy_sessions()
            self._active_mode = "idle"
            return

        active_list = [self._streams[sid] for sid in sorted(self._streams.keys())]
        dst_ver = self.df2_ver if target_mode == "df2" else self.plain_ver
        assert len(active_list) <= dst_ver.B, (len(active_list), dst_ver.B)

        if self._active_mode == "idle":
            # Nothing currently loaded on a decode engine; caller will install newly added stream(s)
            self._active_mode = target_mode
            return

        src_ver = self._current_verify()
        src_slots = [s.slot for s in active_list]
        seq_lens = [self.sparse_mgr.sessions[s.sid].seq_len for s in active_list]
        dst_slots = list(range(len(active_list)))

        t_sw = time.perf_counter()
        # 1. Extract exact committed GDN, QSA indexer ring, and PLE state from source engine
        gdn_states = flush_and_extract_gdn_slots(src_ver, src_slots)
        qsa_rings = extract_qsa_ring_slots(src_ver, src_slots, seq_lens)
        ple_states = extract_ple_slots(src_ver, src_slots)

        # 2. Install into destination engine (compacted into slots 0..len-1; KV pages stay 100% in-place!)
        install_gdn_slots(dst_ver, dst_slots, gdn_states, reset_all=True)
        install_qsa_ring_slots(dst_ver, dst_slots, qsa_rings, reset_all=True)
        install_ple_slots(dst_ver, dst_slots, ple_states, reset_all=True)

        # 3. Update slot assignments & drafter context
        for new_slot, strm in zip(dst_slots, active_list):
            strm.slot = new_slot
            strm.mode_switches += 1
            if target_mode == "df2":
                # Switching Plain -> DF2: reset drafter_L=0 cleanly (zero re-prefill!
                # First DF2 verify cycle populates live target tap_bufs into drafter immediately!)
                if strm.pending_taps is not None:
                    strm.drafter_L = install_drafter_slot_taps(self.drafter, new_slot, strm.pending_taps)
                    strm.pending_taps = None
                else:
                    strm.drafter_L = 0
            else:
                strm.pending_taps = None

        prev_mode = self._active_mode
        self._active_mode = target_mode
        self.total_mode_switches += 1
        if prev_mode == "df2" and target_mode == "plain":
            self.total_df2_to_plain += 1
        elif prev_mode == "plain" and target_mode == "df2":
            self.total_plain_to_df2 += 1

        self._ttnn.synchronize_device(self.dev)
        self._log(
            f"MODE SWITCH {prev_mode} -> {target_mode} | B={len(active_list)} streams "
            f"| 0 KV pages migrated | switch_ms={(time.perf_counter() - t_sw) * 1e3:.1f}ms"
        )

    def _rebalance_mode(self) -> None:
        n = len(self._streams)
        if n == 0:
            self._switch_mode("idle")
        elif n <= self.df2_max_b:
            self._switch_mode("df2")
        else:
            self._switch_mode("plain")

    # ------------------------------------------------------------------
    # Prefill (4-Card Phase-4 Turbo Prefill + Exact Short/Tail Handling)
    # ------------------------------------------------------------------

    def _prefill_turbo_blk4(
        self,
        sid: int,
        ids_pf: Sequence[int],
        capture_taps: bool = True,
    ) -> Tuple[int, Optional[torch.Tensor], Dict, List]:
        """Run 4-card Phase-4 Turbo Prefill directly into `sid`'s Blk4PageManager physical pages.

        Requires `len(ids_pf) >= PREFILL_CHUNK_THRESH` and `len(ids_pf) % 4 == 0` so all
        written Lightning Indexer blocks are 100% pad-free and the QSA ring starts cleanly at 0.
        """
        ttnn = self._ttnn
        C_ = self._C
        n_pf = len(ids_pf)
        assert n_pf >= PREFILL_CHUNK_THRESH and n_pf % 4 == 0, n_pf

        # Compute max padded position written by TPPrefillB so Blk4PageManager covers every written row
        rem_last = n_pf % CHUNK
        if rem_last == 0:
            padded_end = n_pf
        else:
            c_last = next((b for b in PREFILL_BUCKETS if b >= rem_last), CHUNK)
            padded_end = (n_pf - rem_last) + c_last

        self.sparse_mgr.create_empty_session(sid)
        pts, _ = self.sparse_mgr.reserve_step([sid], R=padded_end)
        self._fl_long_bf8_hooks.set_model_page_table(self.m, pts[0])

        self.m.reset(0)
        last_lg = None
        for off in range(0, n_pf, CHUNK):
            ch = [int(x) for x in ids_pf[off:off + CHUNK]]
            valid = len(ch)
            c_rows = CHUNK if valid >= CHUNK else next((b for b in PREFILL_BUCKETS if b >= valid), CHUNK)
            is_last = (off + CHUNK >= n_pf)
            if is_last and capture_taps:
                self.pf.arm_tail_taps(min(n_pf, self.seed_tail_n))
            if c_rows > valid:
                ch = ch + [ch[-1]] * (c_rows - valid)
            last_lg = self.pf.prefill(0, off, ch, valid)
        ttnn.synchronize_device(self.dev)

        # Commit exact n_pf tokens (automatically frees any extra padding page if padded_end crossed 1024!)
        self.sparse_mgr.commit_step([sid], [n_pf])

        f = last_lg.reshape(-1)
        y0 = int(f[0]) if f.numel() == 1 else int(f[:C_.VOCAB].argmax())

        taps_h = None
        if capture_taps:
            pf_taps, _pf_n, meta = self.pf.take_prefill_taps()
            if pf_taps is not None:
                r0, _r1, v_last, k_tail = meta
                t_off = (v_last - k_tail) - r0
                if k_tail > 0:
                    taps_h = torch.cat(
                        [
                            ttnn.to_torch(ttnn.get_device_tensors(t)[0])
                            .to(torch.bfloat16)[:, :, t_off:t_off + k_tail, :]
                            .contiguous()
                            for t in pf_taps
                        ],
                        dim=3,
                    ).contiguous()
                for t in pf_taps:
                    ttnn.deallocate(t)

        # Extract prefilled GDN + PLE state from session 0
        gdn_one = extract_prefill_gdn_state(self.m, self.df2_ver.gdn_b4)
        gdn_by_layer = {L: [st] for L, st in gdn_one.items()}
        ple_states = []
        if self.df2_ver.ple_layer > 0:
            src_ple = self.m.ples[0]
            ple_states = [(list(src_ple.hist), src_ple.cbuf.clone().contiguous())]

        return y0, taps_h, gdn_by_layer, ple_states

    def _advance_tokens_isolated(
        self,
        sid: int,
        toks: Sequence[int],
        init_gdn: Optional[Dict],
        init_ple: Optional[List],
        init_rings: Optional[Dict],
        use_ver,
        capture_taps: bool = False,
    ) -> Tuple[int, Optional[torch.Tensor], Dict, Dict, List]:
        """Advance `toks` for `sid` on an IDLE verify engine (`use_ver`) in slot 0 without touching other streams."""
        ttnn = self._ttnn
        R = use_ver.R
        B = use_ver.B

        if init_gdn is not None:
            install_gdn_slots(use_ver, [0], init_gdn, reset_all=True)
        else:
            use_ver.gdn_meta.reset()
            # Zero base_rec and conv_hist0 for slot 0 cleanly
            zero_gdn = {}
            for L, st in use_ver.gdn_turbo_st.items():
                nd = len(ttnn.get_device_tensors(st.base_rec))
                zero_gdn[L] = [(
                    [torch.zeros(1, st.Nv, 128, 128, dtype=torch.bfloat16) for _ in range(nd)],
                    [torch.zeros(st.Nv, 3 * 512, dtype=torch.bfloat16) for _ in range(nd)],
                )]
            install_gdn_slots(use_ver, [0], zero_gdn, reset_all=True)

        install_qsa_ring_slots(use_ver, [0], init_rings, reset_all=True)
        if use_ver.ple_layer > 0:
            if init_ple:
                install_ple_slots(use_ver, [0], init_ple, reset_all=True)
            else:
                from flash_card import H, HC
                install_ple_slots(use_ver, [0], [([], torch.zeros((9, HC * H), dtype=torch.float32))], reset_all=True)

        dummies = self._ensure_dummy_sessions(B - 1)
        sids_pad = [sid] + dummies
        y_last = int(toks[-1])
        collected_taps: List[torch.Tensor] = []

        off = 0
        n_tok = len(toks)
        while off < n_tok:
            chunk = [int(x) for x in toks[off:off + R]]
            k_real = len(chunk)
            if R == 1:
                tok_in = [chunk[0]] + [100] * (B - 1)
                v_ids = use_ver.step_batch(tok_in, sids_pad, trace=True)
                use_ver.commit_batch_step(sids_pad, tok_in, active_mask=[True] + [False] * (B - 1), trace=True)
                y_last = int(v_ids[0])
            else:
                row0 = chunk + [chunk[-1]] * (R - k_real)
                tok_in = [row0] + [[100] * R for _ in range(B - 1)]
                v_all = use_ver.step_batch(tok_in, sids_pad, trace=True)
                keeps = [k_real] + [0] * (B - 1)
                acc_toks = [chunk] + [[] for _ in range(B - 1)]
                use_ver.commit_batch_step(sids_pad, keeps, acc_toks, trace=True)
                y_last = int(v_all[0][k_real - 1])
                if capture_taps and getattr(use_ver, "tap_bufs", None) is not None:
                    # Gather slot-0 rows [0..k_real-1] from all 5 tap_bufs [1, 1, M, H]
                    t_cat = torch.cat(
                        [
                            ttnn.to_torch(ttnn.get_device_tensors(tb)[0])
                            .to(torch.bfloat16)[:, :, :k_real, :]
                            .contiguous()
                            for tb in use_ver.tap_bufs
                        ],
                        dim=3,
                    )
                    collected_taps.append(t_cat)
            off += k_real

        ttnn.synchronize_device(self.dev)
        seq_len_now = self.sparse_mgr.sessions[sid].seq_len
        out_gdn = flush_and_extract_gdn_slots(use_ver, [0])
        out_rings = extract_qsa_ring_slots(use_ver, [0], [seq_len_now])
        out_ple = extract_ple_slots(use_ver, [0])
        taps_h = None
        if collected_taps:
            taps_h = torch.cat(collected_taps, dim=2)[:, :, -self.seed_tail_n:, :].contiguous()
        return y_last, taps_h, out_gdn, out_rings, out_ple

    # ------------------------------------------------------------------
    # Public Stream Lifecycle API
    # ------------------------------------------------------------------

    def add_stream(
        self,
        prompt_ids: Sequence[int],
        max_tokens: int = 256,
        stop_ids: Optional[Sequence[int]] = None,
    ) -> AdaptiveStream:
        """Prefill one prompt and insert it into the active batch (auto-switches DF2 <-> Plain if needed!)."""
        assert len(self._streams) < self.plain_max_b, (
            f"Batch full: {len(self._streams)} >= plain_max_b={self.plain_max_b}"
        )
        ids = [int(x) for x in prompt_ids]
        assert len(ids) >= 1, "Empty prompt_ids"
        P = len(ids)
        assert P + 16 < self.max_ctx, f"Prompt length {P} exceeds max_ctx={self.max_ctx}"

        t_pf0 = time.perf_counter()
        sid = self._next_sid
        self._next_sid += 1

        # Determine target mode AFTER this stream joins!
        new_count = len(self._streams) + 1
        target_mode = "df2" if new_count <= self.df2_max_b else "plain"
        want_taps = (target_mode == "df2")

        # If adding this stream crosses DF2 -> Plain, switch existing streams to Plain FIRST
        # so `self.df2_ver` becomes 100% IDLE (handy for any short/tail prefill)!
        if self._active_mode == "df2" and target_mode == "plain":
            self._switch_mode("plain")

        if P >= PREFILL_CHUNK_THRESH:
            n_pf = (P // 4) * 4
            tail = ids[n_pf:]
            y0, taps_h, gdn_st, ple_st = self._prefill_turbo_blk4(sid, ids[:n_pf], capture_taps=want_taps)
            qsa_rings = None  # n_pf % 4 == 0 -> exact zero QSA ring!
            if tail:
                # 1..3 tail tokens: run on whichever decode engine is currently IDLE!
                idle_ver = self.plain_ver if self._active_mode == "df2" else self.df2_ver
                y0, tail_taps, gdn_st, qsa_rings, ple_st = self._advance_tokens_isolated(
                    sid, tail, gdn_st, ple_st, None, idle_ver,
                    capture_taps=(want_taps and idle_ver is self.df2_ver),
                )
                if want_taps and tail_taps is not None:
                    if taps_h is not None:
                        taps_h = torch.cat([taps_h, tail_taps], dim=2)[:, :, -self.seed_tail_n:, :].contiguous()
                    else:
                        taps_h = tail_taps
        else:
            # Short prompt (P < 512): create empty session and step cleanly without disturbing active streams!
            self.sparse_mgr.create_empty_session(sid)
            if self._active_mode in ("idle", "plain"):
                # df2_ver is 100% IDLE -> fast R=8 prompt stepping + exact tap capture!
                y0, taps_h, gdn_st, qsa_rings, ple_st = self._advance_tokens_isolated(
                    sid, ids, None, None, None, self.df2_ver, capture_taps=want_taps,
                )
            elif P <= 16:
                # Active mode is df2 -> plain_ver is 100% IDLE -> <=16 fast R=1 steps (zero disruption!)
                y0, taps_h, gdn_st, qsa_rings, ple_st = self._advance_tokens_isolated(
                    sid, ids, None, None, None, self.plain_ver, capture_taps=False,
                )
            else:
                # Active mode is df2 and 16 < P < 512: snapshot <=3 active df2 slots (<5ms),
                # run fast R=8 prefill on df2_ver slot 0, then restore active slots!
                act_list = [self._streams[s] for s in sorted(self._streams.keys())]
                act_slots = [s.slot for s in act_list]
                act_lens = [self.sparse_mgr.sessions[s.sid].seq_len for s in act_list]
                saved_gdn = flush_and_extract_gdn_slots(self.df2_ver, act_slots)
                saved_rings = extract_qsa_ring_slots(self.df2_ver, act_slots, act_lens)
                saved_ple = extract_ple_slots(self.df2_ver, act_slots)

                y0, taps_h, gdn_st, qsa_rings, ple_st = self._advance_tokens_isolated(
                    sid, ids, None, None, None, self.df2_ver, capture_taps=want_taps,
                )

                install_gdn_slots(self.df2_ver, act_slots, saved_gdn, reset_all=True)
                install_qsa_ring_slots(self.df2_ver, act_slots, saved_rings, reset_all=True)
                install_ple_slots(self.df2_ver, act_slots, saved_ple, reset_all=True)

        pf_s = time.perf_counter() - t_pf0
        self.total_prefill_tokens += P
        self.total_prefill_s += pf_s

        # Install the new stream into the active target engine!
        was_idle = (self._active_mode == "idle")
        if was_idle:
            self._active_mode = target_mode
        dst_ver = self.df2_ver if self._active_mode == "df2" else self.plain_ver
        free_sl = self._free_slots(dst_ver.B)
        assert free_sl, f"No free slot in {self._active_mode} engine (cap={dst_ver.B})"
        dst_slot = free_sl[0]

        install_gdn_slots(dst_ver, [dst_slot], gdn_st, reset_all=was_idle)
        install_qsa_ring_slots(dst_ver, [dst_slot], qsa_rings, reset_all=was_idle)
        install_ple_slots(dst_ver, [dst_slot], ple_st, reset_all=was_idle)

        drafter_L = 0
        if self._active_mode == "df2":
            drafter_L = install_drafter_slot_taps(self.drafter, dst_slot, taps_h)

        stops = set(self.eos_ids)
        if stop_ids:
            stops.update(int(x) for x in stop_ids)

        strm = AdaptiveStream(
            sid=sid,
            prompt_ids=ids,
            max_tokens=max(1, int(max_tokens)),
            stop_ids=stops,
            anchor_tok=y0,
            gen_ids=[],
            slot=dst_slot,
            drafter_L=drafter_L,
            prefill_s=pf_s,
            decode_start_t=time.perf_counter(),
        )
        # Emit first token y0 immediately (standard causal LM prefill -> first token semantics)
        self._accept_tokens(strm, [y0])
        self._streams[sid] = strm
        if strm.finished:
            self.remove_stream(sid)
        return strm

    def _accept_tokens(self, strm: AdaptiveStream, new_toks: Sequence[int]) -> List[int]:
        emitted = []
        for tid in new_toks:
            tid = int(tid)
            if tid in strm.stop_ids:
                strm.finished = True
                strm.finish_reason = "stop"
                break
            strm.gen_ids.append(tid)
            emitted.append(tid)
            if len(strm.gen_ids) >= strm.max_tokens:
                strm.finished = True
                strm.finish_reason = "length"
                break
        return emitted

    def remove_stream(self, sid: int) -> Optional[AdaptiveStream]:
        """Free a stream's KV pages immediately and rebalance mode (Plain -> DF2 -> idle) if threshold crossed."""
        strm = self._streams.pop(sid, None)
        if strm is None:
            return None
        if sid in self.sparse_mgr.sessions:
            st = self.sparse_mgr.sessions[sid]
            if st.spec_extra_pages:
                self.sparse_mgr.commit_step([sid], [0])
            self.sparse_mgr.free_session(sid)
        strm.slot = -1
        self._rebalance_mode()
        return strm

    def step(self, trace: bool = True) -> Dict[int, List[int]]:
        """Execute ONE adaptive decode step across all currently active streams.

        Automatically runs:
          - Unified MT / B4 Sparse DFlash2 (R=8) when `1 <= active <= df2_max_b`
          - Optimized Sparse Plain (R=1)         when `active > df2_max_b`
        Returns: dict[sid] -> list of newly emitted token IDs on this step.
        Finished streams are automatically freed from Blk4PageManager before returning.
        """
        if not self._streams:
            if self._active_mode != "idle":
                self._switch_mode("idle")
            return {}

        self._rebalance_mode()
        if self._active_mode == "df2":
            return self._step_df2(trace=trace)
        return self._step_plain(trace=trace)

    def _step_df2(self, trace: bool = True) -> Dict[int, List[int]]:
        ver = self.df2_ver
        B = ver.B
        R = ver.R
        slot_to_strm: Dict[int, AdaptiveStream] = {s.slot: s for s in self._streams.values()}
        n_dummy = B - len(slot_to_strm)
        dummies = self._ensure_dummy_sessions(n_dummy)

        sids_b: List[int] = []
        anchors_b: List[int] = []
        Ls_b: List[int] = []
        d_idx = 0
        for b in range(B):
            strm = slot_to_strm.get(b)
            if strm is not None:
                # Prevent drafter KV overflow on very long generations (> maxc tokens)
                if strm.drafter_L + R > self.drafter.maxc:
                    strm.drafter_L = 0
                sids_b.append(strm.sid)
                anchors_b.append(strm.anchor_tok)
                Ls_b.append(strm.drafter_L)
            else:
                sids_b.append(dummies[d_idx])
                anchors_b.append(100)
                Ls_b.append(0)
                d_idx += 1

        # 1. Batched BF8+HiFi2 DFlash2 Draft (R-1 = 7 draft tokens per slot)
        props = self.drafter.draft_batch(anchors_b, Ls_b, self.m.embed, trace=trace)
        tok_in = [[anchors_b[b]] + [int(x) for x in props[b]] for b in range(B)]

        # 2. Unified MT / B4 Sparse Target Verify (R = 8)
        v_all = ver.step_batch(tok_in, sids_b, trace=trace)

        # 3. Greedy speculative acceptance per active slot
        keeps = [0] * B
        acc_toks: List[List[int]] = [[] for _ in range(B)]
        emitted_map: Dict[int, List[int]] = {}
        finished_sids: List[int] = []

        for b in range(B):
            strm = slot_to_strm.get(b)
            if strm is None:
                continue
            prop = props[b]
            v_ids = v_all[b]
            kp = 1
            for k_i in range(len(prop)):
                if int(v_ids[k_i]) == int(prop[k_i]):
                    kp += 1
                else:
                    break
            accepted = [int(v_ids[k_i]) for k_i in range(kp)]
            keeps[b] = kp
            acc_toks[b] = accepted
            strm.anchor_tok = accepted[-1]
            strm.df2_tokens += kp
            strm.df2_cycles += 1
            self.total_df2_tokens += kp
            self.total_df2_cycles += 1
            emitted_map[strm.sid] = self._accept_tokens(strm, accepted)
            if strm.finished or (self.sparse_mgr.sessions[strm.sid].seq_len + kp + R >= self.max_ctx - 16):
                if not strm.finished:
                    strm.finished = True
                    strm.finish_reason = "length"
                finished_sids.append(strm.sid)

        # 4. Commit target KV + GDN + PLE and append verified taps to batched drafter!
        ver.commit_batch_step(sids_b, keeps, acc_toks, trace=trace)
        self.drafter.append_ctx_batch(ver.tap_bufs, Ls_b, keeps, trace=trace, update_rope=False)
        for b, strm in slot_to_strm.items():
            strm.drafter_L += keeps[b]

        # 5. Free finished streams immediately (zero KV leaks; auto-rebalances if empty!)
        for sid in finished_sids:
            self.remove_stream(sid)
        return emitted_map

    def _step_plain(self, trace: bool = True) -> Dict[int, List[int]]:
        ver = self.plain_ver
        B = ver.B
        slot_to_strm: Dict[int, AdaptiveStream] = {s.slot: s for s in self._streams.values()}
        n_dummy = B - len(slot_to_strm)
        dummies = self._ensure_dummy_sessions(n_dummy)

        sids_b: List[int] = []
        toks_b: List[int] = []
        active_mask: List[bool] = []
        d_idx = 0
        for b in range(B):
            strm = slot_to_strm.get(b)
            if strm is not None:
                sids_b.append(strm.sid)
                toks_b.append(strm.anchor_tok)
                active_mask.append(True)
            else:
                sids_b.append(dummies[d_idx])
                toks_b.append(100)
                active_mask.append(False)
                d_idx += 1

        # 1. Optimized Sparse Plain Verify (R=1, Single-Wave QSA, Coalesced H2D, Fused HC2_M32_AG4)
        next_ids = ver.step_batch(toks_b, sids_b, trace=trace)
        ver.commit_batch_step(sids_b, toks_b, active_mask=active_mask, trace=trace)

        emitted_map: Dict[int, List[int]] = {}
        finished_sids: List[int] = []
        for b, strm in slot_to_strm.items():
            nxt = int(next_ids[b])
            strm.anchor_tok = nxt
            strm.plain_tokens += 1
            strm.plain_steps += 1
            self.total_plain_tokens += 1
            emitted_map[strm.sid] = self._accept_tokens(strm, [nxt])
            if strm.finished or (self.sparse_mgr.sessions[strm.sid].seq_len + 8 >= self.max_ctx - 16):
                if not strm.finished:
                    strm.finished = True
                    strm.finish_reason = "length"
                finished_sids.append(strm.sid)
        self.total_plain_steps += 1

        # Free finished streams immediately (auto-switches Plain -> DF2 when active drops <= df2_max_b!)
        for sid in finished_sids:
            self.remove_stream(sid)
        return emitted_map

    def close(self) -> None:
        """Cleanly release all active streams, traces, and device mesh."""
        for sid in list(self._streams.keys()):
            self.remove_stream(sid)
        self._release_all_dummy_sessions()
        try:
            self.sparse_mgr.check_invariants()
        except Exception as e:
            self._log(f"WARNING on close check_invariants: {e}")
        for obj in (self.drafter, self.df2_ver, self.plain_ver):
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
        try:
            self.mc.close()
        except Exception:
            pass
