# SPDX-License-Identifier: Apache-2.0
"""Q4_PAGED_B4_SPARSE=1 (default OFF): Multi-Stream Batched Sparse Lightning Indexer (Top-2048) QSA Engine!

Eliminates the O(B * D) GDDR6 bandwidth bottleneck of dense paged_scaled_dot_product_attention_decode
at deep contexts (32k -> 256k) by enabling Qwen3.8/Qwen4's native Sparse Lightning Indexer (CR=4,
TOPB=512 blocks = 2,048 tokens) inside batched decode for ALL B in 1..32 (Plain R=1 AND DFlash2 R=8):

  1. Blk4PageManager: 1,024-token page allocator with automatic shared-prefix refcounting directly over
     the model's native LongKVStoreBF8 (blk4 layout) + IdxStoreBF8 (k_pages) — ZERO duplicate KV store
     and ZERO D2D prefill copy!
  2. QSASparseStepBatch: Persistent trace-safe step buffers (pt_all [1,1,B,288], per-wave pos/vlen/bcs,
     cos256/sin256 [1,1,M,256], shared compact gather scratch [M*65, NKV, 32, 256] + static_pt_M).
  3. QSASparseVerifyBatch: Per-QSA-layer traced runner:
       - 16-core DramLin(_pf_wall) at M = B*R <= 32 (1 exact M-tile!)
       - Wave loop (W = ceil(M/8), <= 4 waves for M=32):
           a. long_qkv_pre (existing kernel, 0 changes) -> q_dec, gpk, k_w, v_w, qi_w, ki_w
           b. qsa_write_decode_blk4_batch_dm -> zero-touch blk4 write via per-stream pt_all[b]
           c. qsa_idx_ring_pack_batch_dm -> per-stream ring/mean4/RMSNorm/RoPE64/bf8-patch into k_pages
           d. qsa_idx_topk_batch_dm -> 110c shared-page fast path + divergent-page exact Top-512
           e. qsa_sparse_gather_blk4_batch_dm -> Dual-NOC zero-unpack gather with phys_b4 L1 dedup cache
       - 1 single paged_scaled_dot_product_attention_decode over constant 2k gathered KV (65 tiles/row!)
       - attnpo -> wod DramLin -> [1, 1, M, H] L1!
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import ttnn

import fl_qsa_long_bf8 as lkv
import fl_qsa_idx_turbo as lidx

ENABLED = os.environ.get("Q4_PAGED_B4_SPARSE", "0") == "1"
SINGLE_WAVE = os.environ.get("Q4_SPARSE_SINGLE_WAVE", "0") == "1"

_HERE = os.path.dirname(os.path.abspath(__file__))
_KDIR_ATTNP = os.path.join(_HERE, "kernels", "attnp")
_KDIR_LONGKV = os.path.join(_HERE, "kernels", "longkv")
_KDIR_IDX = os.path.join(_HERE, "kernels_idx")

KV_PAGE_TOKENS = 1024
PT_COLS = 288           # 288 * 1024 = 294,912 tokens (> 262,144 max_pos); 288*4 = 1152 B (64-B aligned!)
PT_BYTES = PT_COLS * 4  # 1,152 B per stream page table
PAGES_PER_ROW = 65      # 64 tiles (2048 tok) + 1 tail tile (<=3 tok)
PT_GATHER_COLS = 96     # >= 65, multiple of 32
TB8 = 1088
TB16 = 2048
PB_K = 4352

TILE = ttnn.TILE_LAYOUT
RM = ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def _acc(*ts):
    return [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def _cb_list(crs, specs):
    return [
        ttnn.CBDescriptor(
            total_size=pg * n,
            core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=pg)],
        )
        for (i, n, pg, dt) in specs
    ]


@dataclass
class Blk4Session:
    sid: int
    pages: List[int] = field(default_factory=list)  # logical_page -> phys_page (1024 tokens/page)
    seq_len: int = 0
    spec_extra_pages: List[int] = field(default_factory=list)


class Blk4PageManager:
    """Lightweight 1,024-token page allocator with shared-prefix refcounting over LongKVStoreBF8 + IdxStoreBF8."""

    def __init__(self, num_pages: int, max_sessions: int = 32, protected_prefix_pages: int = 0):
        self.num_pages = int(num_pages)
        self.page_size = KV_PAGE_TOKENS
        self.max_sessions = int(max_sessions)
        self.protected_prefix_pages = int(protected_prefix_pages)
        self.reset_all()

    def set_protected_prefix_pages(self, n_pages: int):
        assert len(self.sessions) == 0, "Cannot change protected_prefix_pages while sessions are active"
        self.protected_prefix_pages = int(n_pages)
        self.reset_all()

    def reset_all(self):
        self._free: List[int] = list(range(self.num_pages - 1, self.protected_prefix_pages - 1, -1))
        self._ref: List[int] = [0] * self.num_pages
        self.sessions: Dict[int, Blk4Session] = {}
        self.peak_active_pages = 0
        self.pt_version = getattr(self, 'pt_version', 0) + 1

    @property
    def num_free_pages(self) -> int:
        return len(self._free)

    @property
    def num_active_pages(self) -> int:
        return sum(1 for r in self._ref if r > 0)

    def _alloc_page(self, from_high: bool = False) -> int:
        if not self._free:
            raise RuntimeError(f"Blk4PageManager OOM: all {self.num_pages} pages ({self.num_pages * 1024:,} tok) used!")
        p = self._free.pop(0) if from_high else self._free.pop()
        self._ref[p] = 1
        act = self.num_active_pages
        if act > self.peak_active_pages:
            self.peak_active_pages = act
        return p

    def _free_page(self, p: int):
        self._ref[p] -= 1
        assert self._ref[p] >= 0, (p, self._ref[p])
        if self._ref[p] == 0 and p >= self.protected_prefix_pages:
            self._free.append(p)

    def register_shared_prefix(self, sids: Sequence[int], prefix_len: int) -> List[int]:
        """Bind all `sids` to shared physical pages [0 .. prefix_pages - 1] (prefix_len multiple of 1024)."""
        assert prefix_len % KV_PAGE_TOKENS == 0, f"prefix_len={prefix_len} must be multiple of {KV_PAGE_TOKENS}"
        n_sh = prefix_len // KV_PAGE_TOKENS
        assert len(self.sessions) == 0, f"Expected empty sessions, got {list(self.sessions)}"
        self.reset_all()
        if n_sh <= self.protected_prefix_pages:
            sh_pages = list(range(n_sh))
            for p in sh_pages:
                self._ref[p] = len(sids)
        else:
            sh_pages = list(range(self.protected_prefix_pages))
            for p in sh_pages:
                self._ref[p] = len(sids)
            for _ in range(self.protected_prefix_pages, n_sh):
                p = self._alloc_page()
                self._ref[p] = len(sids)
                sh_pages.append(p)
            assert sh_pages == list(range(n_sh)), sh_pages
        act = self.num_active_pages
        if act > self.peak_active_pages:
            self.peak_active_pages = act
        for sid in sids:
            self.sessions[sid] = Blk4Session(sid=sid, pages=list(sh_pages), seq_len=prefix_len)
        self.pt_version += 1
        return sh_pages

    def create_empty_session(self, sid: int):
        assert sid not in self.sessions
        self.sessions[sid] = Blk4Session(sid=sid, pages=[], seq_len=0)
        self.pt_version += 1

    def reserve_step(self, sids: Sequence[int], R: int, from_high: bool = False) -> Tuple[List[List[int]], List[int]]:
        """Ensure each session in `sids` has private writable page(s) for [seq_len .. seq_len + R - 1].
        Returns (page_tables_per_sid, start_positions_per_sid).
        """
        pts = []
        p0s = []
        for sid in sids:
            st = self.sessions[sid]
            assert not st.spec_extra_pages, f"Uncommitted spec step on sid={sid}"
            p0 = st.seq_len
            need_pages = (p0 + R - 1) // KV_PAGE_TOKENS + 1
            while len(st.pages) < need_pages:
                pg = self._alloc_page(from_high=from_high)
                st.pages.append(pg)
                st.spec_extra_pages.append(pg)
                self.pt_version += 1
            # If the last page for p0 is shared (ref > 1), that cannot happen when prefix_len % 1024 == 0
            assert self._ref[st.pages[p0 // KV_PAGE_TOKENS]] == 1, (
                f"Attempted write into shared page {st.pages[p0 // KV_PAGE_TOKENS]} (ref={self._ref[st.pages[p0 // KV_PAGE_TOKENS]]})"
            )
            pts.append(st.pages)
            p0s.append(p0)
        return pts, p0s

    def commit_step(self, sids: Sequence[int], keeps: Sequence[int]):
        """Advance seq_len by keep[i] and reclaim any speculative extra page not crossed."""
        for sid, kp in zip(sids, keeps):
            st = self.sessions[sid]
            st.seq_len += int(kp)
            keep_pages = (st.seq_len + KV_PAGE_TOKENS - 1) // KV_PAGE_TOKENS if st.seq_len > 0 else 0
            while len(st.pages) > keep_pages:
                pg = st.pages.pop()
                self._free_page(pg)
                self.pt_version += 1
            st.spec_extra_pages.clear()

    def free_session(self, sid: int):
        st = self.sessions.pop(sid)
        for p in st.pages:
            self._free_page(p)
        st.pages.clear()
        st.spec_extra_pages.clear()
        self.pt_version += 1

    def check_invariants(self):
        assert len(self.sessions) == 0, f"Active sessions leaked: {list(self.sessions)}"
        exp_free = self.num_pages - self.protected_prefix_pages
        assert len(self._free) == exp_free, f"Leaked pages: {exp_free - len(self._free)}"
        assert all(r == 0 for r in self._ref)


class QSASparseStepBatch:
    """Persistent trace-safe step buffers & shared compact gather scratch for batched sparse QSA (M = B*R <= 32)."""

    def __init__(self, mesh, rope_tab, B: int, R: int, nkv: int = 1, max_streams: int = 32, single_wave: Optional[bool] = None):
        assert 1 <= B * R <= 256 and 1 <= B <= 32 and R in (1, 2, 4, 8), (B, R)
        self.mesh = mesh
        self.B = int(B)
        self.R = int(R)
        self.M = self.B * self.R
        self.MT = (self.M + 31) // 32
        self.M_PAD = self.MT * 32
        self.N_SG = (self.M + 7) // 8
        self.nkv = int(nkv)
        self.max_streams = max(int(max_streams), self.B)
        self.cos_tab, self.sin_tab = rope_tab
        self._rep = ttnn.ReplicateTensorToMesh(mesh)
        self.single_wave = ((SINGLE_WAVE and self.M > 8) or (self.M > 32)) if single_wave is None else bool(single_wave)
        if self.M > 32:
            assert self.single_wave, f"M={self.M} > 32 requires single_wave=True (Q4_SPARSE_SINGLE_WAVE=1)"

        # Wave partitioning:
        #   - default-OFF (single_wave=False): <= 8 rows/wave (legacy wave-8)
        #   - single_wave=True: <= 64 rows/pass by default (or <= 128/256/512 behind opt-in Q4_IDX_MAX_R=256)
        if self.single_wave:
            idx_max_r = min(512, max(32, int(os.environ.get("Q4_IDX_MAX_R", "256"))))
            max_r_pass = idx_max_r if self.M > 32 else 32
            self.b_per_wave = max(1, max_r_pass // self.R)
        else:
            self.b_per_wave = max(1, 8 // self.R)
        self.waves: List[Tuple[int, int, int, int]] = []  # (base_stream_b, w_b, dst_row0, r_act)
        b_cur = 0
        while b_cur < self.B:
            w_b = min(self.b_per_wave, self.B - b_cur)
            self.waves.append((b_cur, w_b, b_cur * self.R, w_b * self.R))
            b_cur += w_b
        self.n_waves = len(self.waves)

        # Unified per-stream page table [1, 1, B, PT_COLS] uint32 RM (1152 B/stream)
        self._pt_h = torch.zeros(1, 1, self.B, PT_COLS, dtype=torch.int32)
        self.pt_all = ttnn.from_torch(self._pt_h, dtype=ttnn.uint32, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)

        # Unified cos256/sin256 [1, 1, M_PAD, 256] bf16 TILE for long_qkv_pre (reads row `srow` 0..M-1)
        c256_rows = self.M_PAD if self.single_wave else self.M
        self._c256_h = torch.ones(1, 1, c256_rows, 256, dtype=torch.bfloat16)
        self._s256_h = torch.zeros(1, 1, c256_rows, 256, dtype=torch.bfloat16)
        self.cos256 = ttnn.from_torch(self._c256_h, dtype=ttnn.bfloat16, layout=TILE, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)
        self.sin256 = ttnn.from_torch(self._s256_h, dtype=ttnn.bfloat16, layout=TILE, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)

        self.pos_all_d = None
        self.vlen_all_d = None
        self.bcs_all_d = None
        self.merge_xy_d = None
        self.merge_xy110_d = None
        self.pos_w_d = []
        self.vlen_w_d = []
        self.bcs_w_d = []
        self._pos_w_h = []
        self._vlen_w_h = []
        self._bcs_w_h = []

        if self.single_wave:
            # Single unified step metadata buffers (ZERO per-wave PCIe uploads!):
            # pos_all [1, 1, 1, pos_cols]: [0..M_PAD-1] = pos, [M_PAD..M_PAD+B-1] = prev_keep
            self.pk_off = self.M_PAD
            self.pos_cols = ((self.M_PAD + self.B + 15) // 16) * 16
            self.pos_bytes = self.pos_cols * 4
            self.vlen_cols = ((self.M_PAD + 15) // 16) * 16
            self.vlen_bytes = self.vlen_cols * 4
            self._pos_all_h = torch.zeros(1, 1, 1, self.pos_cols, dtype=torch.int32)
            self._vlen_all_h = torch.zeros(1, 1, 1, self.vlen_cols, dtype=torch.int32)
            self._bcs_all_h = torch.zeros(1, 1, self.M, 128, dtype=torch.bfloat16)
            self.pos_all_d = ttnn.from_torch(self._pos_all_h, dtype=ttnn.uint32, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)
            self.vlen_all_d = ttnn.from_torch(self._vlen_all_h, dtype=ttnn.uint32, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)
            self.bcs_all_d = ttnn.from_torch(self._bcs_all_h, dtype=ttnn.bfloat16, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)
            # Static 512-B merge core NOC coord table for cid=0..63 (and 1024-B table for all 110 cores for Q4_IDX_MERGE_110C=1)
            gi = lidx._get_geom(mesh)
            mxy = torch.zeros(1, 1, 1, 128, dtype=torch.int32)
            mxy110 = torch.zeros(1, 1, 1, 256, dtype=torch.int32)
            g_sz = mesh.compute_with_storage_grid_size()
            for cid in range(gi["nc"]):
                c = ttnn.CoreCoord(cid % g_sz.x, cid // g_sz.x)
                wc = mesh.worker_core_from_logical_core(c)
                if cid < 64:
                    mxy[0, 0, 0, 2 * cid] = wc.x
                    mxy[0, 0, 0, 2 * cid + 1] = wc.y
                if cid < 128:
                    mxy110[0, 0, 0, 2 * cid] = wc.x
                    mxy110[0, 0, 0, 2 * cid + 1] = wc.y
            self.merge_xy_d = ttnn.from_torch(mxy, dtype=ttnn.uint32, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)
            self.merge_xy110_d = ttnn.from_torch(mxy110, dtype=ttnn.uint32, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)
        else:
            for _, _, _, r_act in self.waves:
                ph = torch.zeros(1, 1, 1, 16, dtype=torch.int32)
                vh = torch.zeros(1, 1, 1, 16, dtype=torch.int32)
                bh = torch.zeros(1, 1, r_act, 128, dtype=torch.bfloat16)
                self._pos_w_h.append(ph)
                self._vlen_w_h.append(vh)
                self._bcs_w_h.append(bh)
                self.pos_w_d.append(ttnn.from_torch(ph, dtype=ttnn.uint32, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep))
                self.vlen_w_d.append(ttnn.from_torch(vh, dtype=ttnn.uint32, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep))
                self.bcs_w_d.append(ttnn.from_torch(bh, dtype=ttnn.bfloat16, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep))

        # Shared compact gather scratch across ALL 12 QSA layers!
        # [M * 65, NKV, 32, 256] bf8 TILE -> at M=32, NKV=1: 36 MiB total (K+V) shared across all 12L!
        self.k_gather = ttnn.allocate_tensor_on_device(
            ttnn.Shape([self.M * PAGES_PER_ROW, self.nkv, 32, 256]), ttnn.bfloat8_b, TILE, mesh, DRAM
        )
        self.v_gather = ttnn.allocate_tensor_on_device(
            ttnn.Shape([self.M * PAGES_PER_ROW, self.nkv, 32, 256]), ttnn.bfloat8_b, TILE, mesh, DRAM
        )
        # Static gather page table [M, PT_GATHER_COLS] int32 RM: row r -> [r*65 .. r*65 + 64, 0, ...]
        pt_g = torch.zeros(self.M, PT_GATHER_COLS, dtype=torch.int32)
        for r in range(self.M):
            pt_g[r, :PAGES_PER_ROW] = torch.arange(r * PAGES_PER_ROW, (r + 1) * PAGES_PER_ROW, dtype=torch.int32)
        self.pt_gather = ttnn.from_torch(pt_g, dtype=ttnn.int32, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)

        self._curpos_h = torch.zeros(self.M, dtype=torch.int32)
        self.curpos_gather = ttnn.from_torch(self._curpos_h, dtype=ttnn.int32, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)
        self.sdpa_slices = []
        if self.M > 96 and (self.M % 64 == 0):
            for s0 in range(0, self.M, 64):
                pt_s = pt_g[s0:s0 + 64, :].contiguous()
                pt_sd = ttnn.from_torch(pt_s, dtype=ttnn.int32, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)
                cp_sh = torch.zeros(64, dtype=torch.int32)
                cp_sd = ttnn.from_torch(cp_sh, dtype=ttnn.int32, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)
                self.sdpa_slices.append((s0, s0 + 64, pt_sd, cp_sd))
        self._prev_keeps = [0] * self.B
        self._r_offs = np.arange(self.R, dtype=np.int32)
        self._pt_np = self._pt_h.view(self.B, PT_COLS).numpy()
        self._curpos_np = self._curpos_h.numpy()
        self._pos_all_np = self._pos_all_h.view(-1).numpy() if self.single_wave else None
        self._vlen_all_np = self._vlen_all_h.view(-1).numpy() if self.single_wave else None
        self._meta_pack_np = None
        self.coalesce_h2d = (os.environ.get("Q4_COALESCE_H2D", "0") == "1") and self.single_wave
        self._pt_prev = None
        self._pt_ver_prev = None
        self._meta_pack_d = None
        self._meta_pack_h = None
        self._pt_ver_prev = None
        self._dev_rope = (os.environ.get('Q4_QSA_DEV_ROPE', '0') == '1') and self.coalesce_h2d
        self._cos_sin_tab_d = None
        self._dev_rope_len = 0
        if self.coalesce_h2d:
            # Pack [pos_all (pos_cols) | vlen_all (vlen_cols) | curpos (M)] uint32 into ONE <=2.5KB H2D buffer!
            self._pack_words = self.pos_cols + self.vlen_cols + self.M
            self._pack_bytes = ((self._pack_words * 4 + 63) // 64) * 64
            self._pack_cols = self._pack_bytes // 4
            self._meta_pack_h = torch.zeros(1, 1, 1, self._pack_cols, dtype=torch.int32)
            self._meta_pack_np = self._meta_pack_h.view(-1).numpy()
            self._meta_pack_d = ttnn.from_torch(self._meta_pack_h, dtype=ttnn.uint32, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)
            if self._dev_rope:
                tab_len = min(int(self.cos_tab.shape[0]), int(os.environ.get('Q4_QSA_DEV_ROPE_MAX', '270336')))
                cs_h = torch.cat([self.cos_tab[:tab_len, :64].to(torch.bfloat16), self.sin_tab[:tab_len, :64].to(torch.bfloat16)], dim=1).contiguous()
                self._cos_sin_tab_d = ttnn.from_torch(cs_h, dtype=ttnn.bfloat16, layout=RM, device=mesh, memory_config=DRAM, mesh_mapper=self._rep)
                self._dev_rope_len = tab_len
                mt_u = self.M_PAD // 32
                self._unpack_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(mt_u - 1, 0))])
                self._unpack_rr = ttnn.RuntimeArgs()
                for mt_i in range(mt_u):
                    self._unpack_rr[mt_i][0] = [mt_i]
                self._unpack_cbs = [
                    ttnn.CBDescriptor(total_size=self._pack_bytes, core_ranges=self._unpack_crs,
                                      format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=self._pack_bytes)]),
                    ttnn.CBDescriptor(total_size=32 * 256, core_ranges=self._unpack_crs,
                                      format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=256)]),
                    ttnn.CBDescriptor(total_size=32 * 256, core_ranges=self._unpack_crs,
                                      format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=256)]),
                    ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=self._unpack_crs,
                                      format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.bfloat16, page_size=2048)]),
                ]
            else:
                self._unpack_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
                self._unpack_cbs = [ttnn.CBDescriptor(
                    total_size=self._pack_bytes, core_ranges=self._unpack_crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=self._pack_bytes)],
                )]

    def reset_ring_history(self):
        self._prev_keeps = [0] * self.B
        self._pt_prev = None

    def run_meta_unpack(self):
        """On-device unpack of coalesced QSA metadata (+ bit-exact RoPE when Q4_QSA_DEV_ROPE=1) inside trace."""
        if not self.coalesce_h2d or self._meta_pack_d is None:
            return
        sl_list = [cp_sd for _, _, _, cp_sd in self.sdpa_slices]
        sl_dummy = sl_list[0] if sl_list else self.curpos_gather
        if self._dev_rope and self._cos_sin_tab_d is not None:
            io_core = [self._meta_pack_d, self.pos_all_d, self.vlen_all_d, self.curpos_gather,
                       self._cos_sin_tab_d, self.cos256, self.sin256, self.bcs_all_d, sl_dummy]
            acc = [v for t in io_core for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            cra = [self._meta_pack_d.buffer_address(), self.pos_all_d.buffer_address(),
                   self.vlen_all_d.buffer_address(), self.curpos_gather.buffer_address(),
                   self._cos_sin_tab_d.buffer_address(), self.cos256.buffer_address(),
                   self.sin256.buffer_address(), self.bcs_all_d.buffer_address()] + [t.buffer_address() for t in sl_list]
            kd = ttnn.KernelDescriptor(
                kernel_source=os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "qsa_meta_unpack_rope_dm.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._unpack_crs,
                compile_time_args=[self._pack_bytes, self.pos_bytes, self.vlen_bytes, self.M * 4, len(sl_list), self.M] + acc,
                runtime_args=self._unpack_rr,
                common_runtime_args=cra,
                config=ttnn.ReaderConfigDescriptor(),
            )
            ttnn.generic_op([self._meta_pack_d, self.pos_all_d, self.vlen_all_d, self.curpos_gather,
                             self._cos_sin_tab_d, self.cos256, self.sin256, self.bcs_all_d] + sl_list,
                            ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=self._unpack_cbs))
            return
        io_core = [self._meta_pack_d, self.pos_all_d, self.vlen_all_d, self.curpos_gather, sl_dummy]
        acc = [v for t in io_core for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [self._meta_pack_d.buffer_address(), self.pos_all_d.buffer_address(),
               self.vlen_all_d.buffer_address(), self.curpos_gather.buffer_address()] + [t.buffer_address() for t in sl_list]
        kd = ttnn.KernelDescriptor(
            kernel_source=os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "qsa_meta_unpack_dm.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._unpack_crs,
            compile_time_args=[self._pack_bytes, self.pos_bytes, self.vlen_bytes, self.M * 4, len(sl_list)] + acc,
            common_runtime_args=cra,
            config=ttnn.ReaderConfigDescriptor(),
        )
        ttnn.generic_op([self._meta_pack_d, self.pos_all_d, self.vlen_all_d, self.curpos_gather] + sl_list,
                        ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=self._unpack_cbs))

    def set_prev_keeps(self, keeps: Sequence[int]):
        assert len(keeps) == self.B
        self._prev_keeps = [int(k) for k in keeps]

    def record_commit(self, keeps: Sequence[int]):
        self.set_prev_keeps(keeps)

    def prepare(self, page_tables: Sequence[Sequence[int]], start_positions: Sequence[int], pt_version=None):
        """Upload per-stream page tables, positions (+ prev_keeps for lazy ring rollback), RoPE tables, vlens, and gather curpos."""
        assert len(page_tables) == self.B and len(start_positions) == self.B
        if self.coalesce_h2d and pt_version is not None:
            need_pt = (pt_version != self._pt_ver_prev)
            pt_key = None
        else:
            pt_key = tuple(tuple(pt_b) for pt_b in page_tables) if self.coalesce_h2d else None
            need_pt = (not self.coalesce_h2d) or (pt_key != self._pt_prev)
        if need_pt:
            self._pt_np.fill(0)
            for b in range(self.B):
                pt_b = page_tables[b]
                n_pt = len(pt_b)
                assert n_pt <= PT_COLS, (n_pt, PT_COLS)
                if n_pt:
                    self._pt_np[b, :n_pt] = pt_b
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._pt_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep), self.pt_all)
            self._pt_prev = pt_key
            self._pt_ver_prev = pt_version

        if self.single_wave:
            p0_arr = np.asarray(start_positions, dtype=np.int32)
            p_flat = (p0_arr[:, None] + self._r_offs[None, :]).reshape(-1)
            v_flat = (p_flat + 1) >> 2
            tl = (p_flat + 1) & 3
            cp_long = np.where(tl > 0, 2048 + tl - 1, 2047)
            cp_flat = np.where(p_flat < 2048, p_flat, cp_long).astype(np.int32, copy=False)

            pos_np = self._pos_all_np
            vlen_np = self._vlen_all_np
            pos_np[:self.M] = p_flat
            pos_np[self.pk_off:self.pk_off + self.B] = self._prev_keeps
            vlen_np[:self.M] = v_flat
            self._curpos_np[:] = cp_flat

            if self._dev_rope and self._cos_sin_tab_d is not None:
                p_max = int(p_flat.max())
                if p_max >= self._dev_rope_len:
                    raise AssertionError(f'pos {p_max} >= dev_rope_len {self._dev_rope_len}')
                pk_np = self._meta_pack_np
                pk_np[:self.pos_cols] = pos_np
                pk_np[self.pos_cols:self.pos_cols + self.vlen_cols] = vlen_np
                pk_np[self.pos_cols + self.vlen_cols:self.pos_cols + self.vlen_cols + self.M] = cp_flat
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._meta_pack_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep), self._meta_pack_d)
                return
            bh = self._bcs_all_h
            pt_idx = torch.from_numpy(p_flat.astype(np.int64))
            jbt_idx = pt_idx & ~3
            self._c256_h[0, 0, :self.M, :64] = self.cos_tab[pt_idx, :64].to(torch.bfloat16)
            self._s256_h[0, 0, :self.M, :64] = self.sin_tab[pt_idx, :64].to(torch.bfloat16)
            bh[0, 0, :self.M, :64] = self.cos_tab[jbt_idx, :64].to(torch.bfloat16)
            bh[0, 0, :self.M, 64:] = self.sin_tab[jbt_idx, :64].to(torch.bfloat16)
            if self.coalesce_h2d:
                pk_np = self._meta_pack_np
                pk_np[:self.pos_cols] = pos_np
                pk_np[self.pos_cols:self.pos_cols + self.vlen_cols] = vlen_np
                pk_np[self.pos_cols + self.vlen_cols:self.pos_cols + self.vlen_cols + self.M] = cp_flat
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._meta_pack_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep), self._meta_pack_d)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(bh, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep), self.bcs_all_d)
            else:
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._pos_all_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep), self.pos_all_d)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._vlen_all_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep), self.vlen_all_d)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(bh, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep), self.bcs_all_d)
        else:
            for wi, (b0, w_b, row0, r_act) in enumerate(self.waves):
                ph = self._pos_w_h[wi]
                vh = self._vlen_w_h[wi]
                bh = self._bcs_w_h[wi]
                ph.zero_()
                vh.zero_()
                for lb in range(w_b):
                    p0 = int(start_positions[b0 + lb])
                    ph[0, 0, 0, 8 + lb] = int(self._prev_keeps[b0 + lb])
                    for r in range(self.R):
                        p = p0 + r
                        mr_w = lb * self.R + r
                        mr_g = row0 + mr_w
                        ph[0, 0, 0, mr_w] = p
                        vh[0, 0, 0, mr_w] = (p + 1) // 4
                        cp = self.cos_tab[p, :64].to(torch.bfloat16)
                        sp = self.sin_tab[p, :64].to(torch.bfloat16)
                        self._c256_h[0, 0, mr_g, :64] = cp
                        self._s256_h[0, 0, mr_g, :64] = sp
                        jb = (p // 4) * 4
                        bh[0, 0, mr_w, :64] = self.cos_tab[jb, :64].to(torch.bfloat16)
                        bh[0, 0, mr_w, 64:] = self.sin_tab[jb, :64].to(torch.bfloat16)
                        if p < 2048:
                            self._curpos_h[mr_g] = p
                        else:
                            tl = (p + 1) & 3
                            self._curpos_h[mr_g] = (2048 + tl - 1) if tl > 0 else 2047
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(ph, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep), self.pos_w_d[wi])
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(vh, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep), self.vlen_w_d[wi])
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(bh, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep), self.bcs_w_d[wi])

        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._c256_h, dtype=ttnn.bfloat16, layout=TILE, mesh_mapper=self._rep), self.cos256)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._s256_h, dtype=ttnn.bfloat16, layout=TILE, mesh_mapper=self._rep), self.sin256)
        if not self.coalesce_h2d:
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._curpos_h, dtype=ttnn.int32, layout=RM, mesh_mapper=self._rep), self.curpos_gather)
            for s0, s1, _, cp_sd in self.sdpa_slices:
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._curpos_h[s0:s1].contiguous(), dtype=ttnn.int32, layout=RM, mesh_mapper=self._rep), cp_sd)

    def close(self):
        for _, _, pt_sd, cp_sd in getattr(self, "sdpa_slices", ()):
            try:
                ttnn.deallocate(pt_sd); ttnn.deallocate(cp_sd)
            except Exception:
                pass
        for attr in ("pt_all", "cos256", "sin256", "k_gather", "v_gather", "pt_gather", "curpos_gather", "pos_all_d", "vlen_all_d", "bcs_all_d", "merge_xy_d", "merge_xy110_d", "_meta_pack_d", "_cos_sin_tab_d"):
            t = getattr(self, attr, None)
            if t is not None:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
                setattr(self, attr, None)
        for lst_attr in ("pos_w_d", "vlen_w_d", "bcs_w_d"):
            lst = getattr(self, lst_attr, None)
            if lst is not None:
                for t in lst:
                    try:
                        ttnn.deallocate(t)
                    except Exception:
                        pass
                setattr(self, lst_attr, None)


class QSASparseVerifyBatch:
    """Per-QSA-layer traced batched sparse Lightning Indexer (Top-2048) decode/verify layer."""

    def __init__(self, lb, step: QSASparseStepBatch):
        """lb: LongBF8Backend attached to lay['mix']._long_bf8 (with blk4 kv_store + idx_store)."""
        assert lb.layout == "blk4", f"QSASparseVerifyBatch requires Q4_LONG_BF8_LAYOUT=blk4, got {lb.layout}"
        assert lb.has_idx_mod and lb.idx_store is not None, "QSASparseVerifyBatch requires Q4_LONG_IDX_TURBO=1"
        lb.ensure_qkv_fuse()

        self.lb = lb
        self.qsa = lb.qsa
        self.mesh = lb.dev
        self.step = step
        self.B = step.B
        self.R = step.R
        self.M = step.M
        self.NH = lb.qsa.nh
        self.NKV = lb.qsa.nkv
        self.HD = getattr(lb.qsa, "hd", 256)
        self.kv_store = lb.kv_store
        self.idx_store = lb.idx_store
        self._rep = ttnn.ReplicateTensorToMesh(self.mesh)
        self.grid = self.mesh.compute_with_storage_grid_size()

        # Per-stream indexer ring + lazy-rollback last_ki buffer [1, 1, B * (4 + R), 128] bf16 RM
        self.ring_stride = 4 + self.R
        self.ring_all = ttnn.zeros((1, 1, self.B * self.ring_stride, 128), dtype=ttnn.bfloat16, layout=RM, device=self.mesh, memory_config=DRAM)

        # SDPA config over compact 2k gathered KV (65 tiles/row, k_chunk_size=256!)
        self.sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(self.grid.x, self.grid.y),
            q_chunk_size=0,
            k_chunk_size=256,
            exp_approx_mode=False,
        )
        self.sdpa_ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )

        # Post-SDPA attnpo geometry (8 cores for NH=6, M <= 32)
        C = ttnn.CoreCoord
        self.post_cores = [C(j, 0) for j in range(8)]
        self.rpost = ttnn.CoreRangeSet([ttnn.CoreRange(C(0, 0), C(7, 0))])

        # Cached core geometries for wave ops
        self._gi = lidx._get_geom(self.mesh)
        self._gather_nc = min(65 * self.NKV, 104)
        self._gather_crs, g_cores = lkv._grid_cores(self._gather_nc)
        self._gather_rta = lkv._make_static_rta(g_cores)

        # Per-wave write & ring core geometries
        self._wr_geom = {}
        self._rg_geom = {}
        for _, w_b, _, _ in step.waves:
            if w_b not in self._wr_geom:
                nc_w = 2 * w_b * self.NKV
                crs_w, cs_w = lkv._grid_cores(nc_w)
                self._wr_geom[w_b] = (crs_w, lkv._make_static_rta(cs_w))
            if w_b not in self._rg_geom:
                crs_r, cs_r = lkv._grid_cores(w_b)
                self._rg_geom[w_b] = (crs_r, lkv._make_static_rta(cs_r))
        if self.step.single_wave:
            crs_wm, cs_wm = lkv._grid_cores(2 * self.B * self.NKV)
            self._wr_mt_geom = (crs_wm, lkv._make_static_rta(cs_wm))
            crs_rm, cs_rm = lkv._grid_cores(self.B)
            self._rg_mt_geom = (crs_rm, lkv._make_static_rta(cs_rm))

    def zero_rings(self):
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.zeros((1, 1, self.B * self.ring_stride, 128), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep),
            self.ring_all,
        )

    def _run_pre_wave(self, qkv, q_dec, gpk, row0: int, r_act: int):
        """Run existing long_qkv_pre on rows [row0 .. row0 + r_act - 1] -> populates q_dec/gpk[row0..], returns (k_w, v_w, qi_w, ki_w)."""
        cfg = self.lb._pre_cfg
        NH, NKV = self.NH, self.NKV
        QS = 4 if (NH % 4 == 0) else 3
        hs_q = NH // QS
        hs_g = NH // 2

        k_w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NKV, r_act, 256]), ttnn.bfloat16, TILE, self.mesh, L1)
        v_w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NKV, r_act, 256]), ttnn.bfloat16, TILE, self.mesh, L1)
        qi_w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 128]), ttnn.bfloat16, TILE, self.mesh, L1)
        ki_w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, r_act, 128]), ttnn.bfloat16, TILE, self.mesh, L1)

        qa = qkv.buffer_address()
        wqa, wka, wia = cfg["wq"].buffer_address(), cfg["wk"].buffer_address(), cfg["wiq"].buffer_address()
        ca, sa, oa = self.step.cos256.buffer_address(), self.step.sin256.buffer_address(), cfg["ones"].buffer_address()
        q_o, k_o, v_o, g_o, qi_o, ki_o = (
            q_dec.buffer_address(), k_w.buffer_address(), v_w.buffer_address(),
            gpk.buffer_address(), qi_w.buffer_address(), ki_w.buffer_address(),
        )
        base_k = NH * 8
        base_v = base_k + NKV * 8
        base_g = base_v + NKV * 8
        base_qi = base_g + NH * 8
        base_ki = base_qi + 16
        src_xt = int(qkv.shape[-1]) // 32

        rq_rt, rk_rt, rqi_rt, rv_rt, rg_rt, rki_rt = (
            ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(),
            ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(),
        )
        wq_rt, wk_rt, wqi_rt, wv_rt, wg_rt, wki_rt = (
            ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(),
            ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(),
        )
        for loc in range(r_act):
            srow = row0 + loc
            pg0 = 8 * srow
            for i in range(QS):
                h0 = i * hs_q
                rq_rt[i][loc] = [qa, wqa, ca, sa, oa, 0, srow, h0, hs_q]
                wq_rt[i][loc] = [q_o, pg0, h0, hs_q, int(i == QS - 1)]
            rk_rt[QS][loc] = [qa, wka, ca, sa, oa, base_k, srow, 0, NKV]
            wk_rt[QS][loc] = [k_o, loc, NKV, r_act, 0]
            rqi_rt[QS + 1][loc] = [qa, wia, ca, sa, oa, base_qi, srow, 0, 4]
            wqi_rt[QS + 1][loc] = [qi_o, loc, 4, r_act, 0]
            rv_rt[QS + 2][loc] = [qa, wka, ca, sa, oa, base_v, srow, 0, NKV]
            wv_rt[QS + 2][loc] = [v_o, loc, NKV, r_act, 0]
            for i in range(2):
                h0 = i * hs_g
                rg_rt[QS + 3 + i][loc] = [qa, wqa, ca, sa, oa, base_g, srow, h0, hs_g]
                wg_rt[QS + 3 + i][loc] = [g_o, pg0, h0, hs_g, int(i == 1)]
            rki_rt[QS + 5][loc] = [qa, wia, ca, sa, oa, base_ki, srow, 0, 1]
            wki_rt[QS + 5][loc] = [ki_o, loc, 1, r_act, 0]

        C = ttnn.CoreCoord
        rng = lambda x0, y0, x1, y1: ttnn.CoreRangeSet([ttnn.CoreRange(C(x0, y0), C(x1, y1))])
        rq = rng(0, 0, QS - 1, r_act - 1)
        rk = rng(QS, 0, QS, r_act - 1)
        rqi = rng(QS + 1, 0, QS + 1, r_act - 1)
        rv = rng(QS + 2, 0, QS + 2, r_act - 1)
        rg = rng(QS + 3, 0, QS + 4, r_act - 1)
        rki = rng(QS + 5, 0, QS + 5, r_act - 1)
        rqk_c = rng(0, 0, QS, r_act - 1)
        rall = rng(0, 0, QS + 5, r_act - 1)

        kd = lambda src, crs, ct, rt, cfg_d: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_ATTNP}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg_d,
        )
        acc_q = _acc(qkv, cfg["wq"], self.step.cos256, self.step.sin256, cfg["ones"]) + [src_xt]
        acc_k = _acc(qkv, cfg["wk"], self.step.cos256, self.step.sin256, cfg["ones"]) + [src_xt]
        acc_i = _acc(qkv, cfg["wiq"], self.step.cos256, self.step.sin256, cfg["ones"]) + [src_xt]
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        kernels = [
            kd("long_qkv_pre_reader.cpp", rq, [0, NH, 8, 8] + acc_q, rq_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_reader.cpp", rk, [1, NKV, 8, 8] + acc_k, rk_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_reader.cpp", rqi, [5, 4, 4, 4] + acc_i, rqi_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_reader.cpp", rv, [2, NKV, 8, 8] + acc_k, rv_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_reader.cpp", rg, [4, NH, 8, 8] + acc_q, rg_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_reader.cpp", rki, [6, 1, 4, 4] + acc_i, rki_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_compute.cpp", rqk_c, cfg["ct256"], [], cc),
            kd("long_qkv_pre_compute.cpp", rqi, cfg["ct128"], [], cc),
            kd("long_qkv_pre_writer.cpp", rq, [0] + _acc(q_dec), wq_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_writer.cpp", rk, [1] + _acc(k_w), wk_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_writer.cpp", rqi, [2] + _acc(qi_w), wqi_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_writer.cpp", rv, [1] + _acc(v_w), wv_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_writer.cpp", rg, [0] + _acc(gpk), wg_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_writer.cpp", rki, [3] + _acc(ki_w), wki_rt, ttnn.WriterConfigDescriptor()),
        ]
        cbs = _cb_list(rall, [
            (0, 8, 2048, ttnn.bfloat16), (1, 8, 2048, ttnn.bfloat16), (2, 4, 2048, ttnn.bfloat16),
            (3, 1, 2048, ttnn.bfloat16), (5, 6, 2048, ttnn.bfloat16), (16, 8, 2048, ttnn.bfloat16),
            (24, 8, 4096, ttnn.float32), (25, 1, 4096, ttnn.float32), (26, 8, 4096, ttnn.float32),
            (27, 8, 4096, ttnn.float32),
        ])
        io = [qkv, cfg["wq"], cfg["wk"], cfg["wiq"], cfg["ones"], self.step.cos256, self.step.sin256,
              q_dec, k_w, v_w, gpk, qi_w, ki_w]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return k_w, v_w, qi_w, ki_w

    def _run_write_wave(self, k_w, v_w, pos_w, b0: int, w_b: int):
        """Zero-touch blk4 KV write for wave streams [b0 .. b0 + w_b - 1]."""
        crs, rta = self._wr_geom[w_b]
        io = [k_w, v_w, pos_w, self.kv_store.k, self.kv_store.v, self.step.pt_all]
        acc_ct = _acc(*io)
        ct_base = [0, self.R, w_b, self.NKV, self.kv_store.nb_max_4, PT_BYTES]
        cra = [t.buffer_address() for t in io] + [int(b0)]
        kd_r = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_write_decode_blk4_batch_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[0] + ct_base + acc_ct,
            runtime_args=rta, common_runtime_args=cra, config=ttnn.ReaderConfigDescriptor(),
        )
        kd_w = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_write_decode_blk4_batch_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[1] + ct_base + acc_ct,
            runtime_args=rta, common_runtime_args=cra, config=ttnn.WriterConfigDescriptor(),
        )
        kd_c = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_write_decode_blk4_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[], runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False),
        )
        cbs = _cb_list(crs, [
            (0, 8, TB16, ttnn.bfloat16),
            (1, 8, TB8, ttnn.bfloat8_b),
            (2, 1, 3520, ttnn.uint8),
            (3, 1, PT_BYTES, ttnn.uint32),
        ])
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd_r, kd_w, kd_c], semaphores=[], cbs=cbs))

    def _run_ring_wave(self, ki_w, bcs_w, pos_w, b0: int, w_b: int):
        """Per-stream fused indexer ring + mean4 + RMSNorm + RoPE64 + bf8 patch into idx_store.k_pages."""
        crs, rta = self._rg_geom[w_b]
        io = [ki_w, self.ring_all, self.lb.ikn_rm, bcs_w, pos_w, self.idx_store.k_pages, self.step.pt_all]
        cra = [t.buffer_address() for t in io] + [int(b0)]
        kd = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_idx_ring_pack_batch_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[self.R, PT_BYTES] + _acc(*io),
            runtime_args=rta, common_runtime_args=cra, config=ttnn.ReaderConfigDescriptor(),
        )
        cbs = _cb_list(crs, [(0, 1, 24576, ttnn.uint8), (1, 1, PT_BYTES, ttnn.uint32)])
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs))

    def _run_idx_topk_wave(self, qi_w, vlen_w, b0: int, w_b: int, r_act: int):
        """110-core shared-page fast path + divergent-page exact Lightning Indexer Top-512 -> L1 blk_ids_w."""
        gi = self._gi
        topk = lidx.TOPB
        out_blk = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, r_act, topk]), ttnn.uint32, RM, self.mesh, L1)
        io = [qi_w, self.idx_store.k_pages, vlen_w, out_blk, self.step.pt_all]
        acc_ct = _acc(*io)
        base_cta = [int(r_act), int(self.R), int(w_b), gi["nc"], int(topk), PT_BYTES]
        crta = [
            qi_w.buffer_address(), self.idx_store.k_pages.buffer_address(),
            vlen_w.buffer_address(), out_blk.buffer_address(),
        ] + gi["merge_xy"] + [self.step.pt_all.buffer_address(), int(b0)]

        k0 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_idx_topk_batch_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=gi["crs110"], compile_time_args=[0] + base_cta + acc_ct,
            runtime_args=gi["rta_cid"], common_runtime_args=crta, config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_idx_topk_batch_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=gi["crs110"], compile_time_args=[1] + base_cta + acc_ct,
            runtime_args=gi["rta_cid"], common_runtime_args=crta, config=ttnn.WriterConfigDescriptor(),
        )
        kc = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_idx_topk_r8_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=gi["crs110"], compile_time_args=[lidx.SCALE_BITS],
            runtime_args=[], config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False,
            ),
        )
        pt_tot_b = w_b * PT_BYTES
        cbs = _cb_list(gi["crs110"], [
            (0, 4, TB16, ttnn.bfloat16),
            (1, 32, TB8, ttnn.bfloat8_b),
            (2, 1, 64, ttnn.uint32),
            (3, 1, 64, ttnn.uint32),
            (4, 1, 64, ttnn.uint32),
            (5, 1, r_act * 256, ttnn.uint8),
            (6, 1, gi["nc"] * 256, ttnn.uint8),
            (7, 1, topk * 8, ttnn.uint32),
            (8, 1, pt_tot_b, ttnn.uint32),
            (9, 1, pt_tot_b, ttnn.uint32),
            (16, 8, TB16, ttnn.bfloat16),
        ])
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=gi["crs110"], initial_value=0)]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=sems, cbs=cbs))
        return out_blk

    def _run_gather_wave(self, blk_ids_w, pos_w, b0: int, w_b: int, row0: int, r_act: int):
        """Dual-NOC bit-exact blk4 sparse gather for wave rows [row0 .. row0 + r_act - 1] -> k_gather/v_gather."""
        io = [self.kv_store.k, self.kv_store.v, blk_ids_w, pos_w, self.step.k_gather, self.step.v_gather, self.step.pt_all]
        acc_ct = _acc(*io)
        ct_base = [int(r_act), int(self.R), int(w_b), self.NKV, self.kv_store.nb_max_4, self._gather_nc, PT_BYTES]
        cra = [t.buffer_address() for t in io] + [int(b0), int(row0)]

        k0 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_sparse_gather_blk4_batch_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._gather_crs, compile_time_args=[0] + ct_base + acc_ct,
            runtime_args=self._gather_rta, common_runtime_args=cra, config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_sparse_gather_blk4_batch_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._gather_crs, compile_time_args=[1] + ct_base + acc_ct,
            runtime_args=self._gather_rta, common_runtime_args=cra, config=ttnn.WriterConfigDescriptor(),
        )
        work_b = 24 * TB8
        meta_b = r_act * 64 + 64
        cache_b = 64 * 4 + 64 * TB8
        pt_tot_b = w_b * PT_BYTES
        cb_specs = [
            (0, 1, work_b, ttnn.uint8), (1, 1, meta_b, ttnn.uint8),
            (2, 1, work_b, ttnn.uint8), (3, 1, meta_b, ttnn.uint8),
            (6, 1, pt_tot_b, ttnn.uint32), (7, 1, pt_tot_b, ttnn.uint32),
        ]
        if r_act > 1:
            cb_specs.extend([(4, 1, cache_b, ttnn.uint8), (5, 1, cache_b, ttnn.uint8)])
        cbs = _cb_list(self._gather_crs, cb_specs)
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k0, k1], semaphores=[], cbs=cbs))

    def _post_m32(self, attn, gpk, out_mc=None):
        mc = out_mc if out_mc is not None else L1
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.M, self.NH * 256]), ttnn.bfloat16, TILE, self.mesh, mc)
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for j, c in enumerate(self.post_cores):
            rr[c.x][c.y] = [j, attn.buffer_address(), gpk.buffer_address()]
            rw[c.x][c.y] = [j, out.buffer_address()]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_ATTNP}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.rpost, compile_time_args=ct, runtime_args=rt, config=cfg,
        )
        kernels = [
            kd("attnpo8_reader.cpp", [self.M] + _acc(attn, gpk), rr, ttnn.ReaderConfigDescriptor()),
            kd("attnpo32_writer.cpp", [self.M, self.NH] + _acc(out), rw, ttnn.WriterConfigDescriptor()),
            kd("attnpo8_compute.cpp", [self.M], [],
               ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
        ]
        cbs = _cb_list(self.rpost, [
            (0, 2, TB16, ttnn.bfloat16), (1, 2, TB16, ttnn.bfloat16), (2, self.NH, TB16, ttnn.bfloat16),
            (3, 1, TB16, ttnn.bfloat16), (16, 2, TB16, ttnn.bfloat16),
        ])
        ttnn.generic_op([attn, gpk, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out

    def _run_pre_mt(self, qkv, q_dec, gpk):
        """1-dispatch multi-tile (M = 1..256) long_qkv_pre_mt on up to 90 cores (10 row-slots x 9 cores)."""
        cfg = self.lb._pre_cfg
        NH, NKV, M, M_PAD, MT, N_SG = self.NH, self.NKV, self.M, self.step.M_PAD, self.step.MT, self.step.N_SG
        QS = 4 if (NH % 4 == 0) else 3
        hs_q = NH // QS
        hs_g = NH // 2
        n_slots = min(M, int(self.grid.y))  # up to 10 parallel row-slots on Blackhole 11x10!

        kv_mc = L1 if M <= 32 else DRAM
        qi_mc = L1 if N_SG <= 8 else DRAM
        k_all = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NKV, M_PAD, 256]), ttnn.bfloat16, TILE, self.mesh, kv_mc)
        v_all = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NKV, M_PAD, 256]), ttnn.bfloat16, TILE, self.mesh, kv_mc)
        qi_all = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N_SG, 32, 128]), ttnn.bfloat16, TILE, self.mesh, qi_mc)
        ki_all = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M_PAD, 128]), ttnn.bfloat16, TILE, self.mesh, kv_mc)

        qa = qkv.buffer_address()
        wqa, wka, wia = cfg["wq"].buffer_address(), cfg["wk"].buffer_address(), cfg["wiq"].buffer_address()
        ca, sa, oa = self.step.cos256.buffer_address(), self.step.sin256.buffer_address(), cfg["ones"].buffer_address()
        q_o, k_o, v_o, g_o, qi_o, ki_o = (
            q_dec.buffer_address(), k_all.buffer_address(), v_all.buffer_address(),
            gpk.buffer_address(), qi_all.buffer_address(), ki_all.buffer_address(),
        )
        base_k = NH * 8
        base_v = base_k + NKV * 8
        base_g = base_v + NKV * 8
        base_qi = base_g + NH * 8
        base_ki = base_qi + 16
        src_xt = int(qkv.shape[-1]) // 32

        rq_rt, rk_rt, rqi_rt, rv_rt, rg_rt, rki_rt = (ttnn.RuntimeArgs() for _ in range(6))
        wq_rt, wk_rt, wqi_rt, wv_rt, wg_rt, wki_rt = (ttnn.RuntimeArgs() for _ in range(6))
        cqk_rt, cqi_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for loc in range(n_slots):
            for i in range(QS):
                h0 = i * hs_q
                rq_rt[i][loc] = [qa, wqa, ca, sa, oa, 0, loc, h0, hs_q]
                wq_rt[i][loc] = [q_o, loc, h0, hs_q, int(i == QS - 1)]
                cqk_rt[i][loc] = [loc]
            rk_rt[QS][loc] = [qa, wka, ca, sa, oa, base_k, loc, 0, NKV]
            wk_rt[QS][loc] = [k_o, loc, NKV, M, 0]
            cqk_rt[QS][loc] = [loc]
            rqi_rt[QS + 1][loc] = [qa, wia, ca, sa, oa, base_qi, loc, 0, 4]
            wqi_rt[QS + 1][loc] = [qi_o, loc, 4, M, 0]
            cqi_rt[QS + 1][loc] = [loc]
            rv_rt[QS + 2][loc] = [qa, wka, ca, sa, oa, base_v, loc, 0, NKV]
            wv_rt[QS + 2][loc] = [v_o, loc, NKV, M, 0]
            for i in range(2):
                h0 = i * hs_g
                rg_rt[QS + 3 + i][loc] = [qa, wqa, ca, sa, oa, base_g, loc, h0, hs_g]
                wg_rt[QS + 3 + i][loc] = [g_o, loc, h0, hs_g, int(i == 1)]
            rki_rt[QS + 5][loc] = [qa, wia, ca, sa, oa, base_ki, loc, 0, 1]
            wki_rt[QS + 5][loc] = [ki_o, loc, 1, M, 0]

        C = ttnn.CoreCoord
        rng = lambda x0, y0, x1, y1: ttnn.CoreRangeSet([ttnn.CoreRange(C(x0, y0), C(x1, y1))])
        rq = rng(0, 0, QS - 1, n_slots - 1)
        rk = rng(QS, 0, QS, n_slots - 1)
        rqi = rng(QS + 1, 0, QS + 1, n_slots - 1)
        rv = rng(QS + 2, 0, QS + 2, n_slots - 1)
        rg = rng(QS + 3, 0, QS + 4, n_slots - 1)
        rki = rng(QS + 5, 0, QS + 5, n_slots - 1)
        rqk_c = rng(0, 0, QS, n_slots - 1)
        rall = rng(0, 0, QS + 5, n_slots - 1)

        kd = lambda src_f, crs, ct, rt, cfg_d: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_ATTNP}/{src_f}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg_d,
        )
        tail_r = [src_xt, M, n_slots]
        acc_q = _acc(qkv, cfg["wq"], self.step.cos256, self.step.sin256, cfg["ones"]) + tail_r
        acc_k = _acc(qkv, cfg["wk"], self.step.cos256, self.step.sin256, cfg["ones"]) + tail_r
        acc_i = _acc(qkv, cfg["wiq"], self.step.cos256, self.step.sin256, cfg["ones"]) + tail_r
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        kernels = [
            kd("long_qkv_pre_mt_reader.cpp", rq, [0, NH, 8, 8] + acc_q, rq_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_mt_reader.cpp", rk, [1, NKV, 8, 8] + acc_k, rk_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_mt_reader.cpp", rqi, [5, 4, 4, 4] + acc_i, rqi_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_mt_reader.cpp", rv, [2, NKV, 8, 8] + acc_k, rv_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_mt_reader.cpp", rg, [4, NH, 8, 8] + acc_q, rg_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_mt_reader.cpp", rki, [6, 1, 4, 4] + acc_i, rki_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_mt_compute.cpp", rqk_c, list(cfg["ct256"]) + [M, n_slots], cqk_rt, cc),
            kd("long_qkv_pre_mt_compute.cpp", rqi, list(cfg["ct128"]) + [M, n_slots], cqi_rt, cc),
            kd("long_qkv_pre_mt_writer.cpp", rq, [0, M, n_slots, MT] + _acc(q_dec), wq_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_mt_writer.cpp", rk, [1, M, n_slots, MT] + _acc(k_all), wk_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_mt_writer.cpp", rqi, [2, M, n_slots, MT] + _acc(qi_all), wqi_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_mt_writer.cpp", rv, [1, M, n_slots, MT] + _acc(v_all), wv_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_mt_writer.cpp", rg, [0, M, n_slots, MT] + _acc(gpk), wg_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_mt_writer.cpp", rki, [3, M, n_slots, MT] + _acc(ki_all), wki_rt, ttnn.WriterConfigDescriptor()),
        ]
        cbs = _cb_list(rall, [
            (0, 8, 2048, ttnn.bfloat16), (1, 8, 2048, ttnn.bfloat16), (2, 4, 2048, ttnn.bfloat16),
            (3, 1, 2048, ttnn.bfloat16), (5, 6, 2048, ttnn.bfloat16), (16, 8, 2048, ttnn.bfloat16),
            (24, 8, 4096, ttnn.float32), (25, 1, 4096, ttnn.float32), (26, 8, 4096, ttnn.float32),
            (27, 8, 4096, ttnn.float32),
        ])
        io = [qkv, cfg["wq"], cfg["wk"], cfg["wiq"], cfg["ones"], self.step.cos256, self.step.sin256,
              q_dec, k_all, v_all, gpk, qi_all, ki_all]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return k_all, v_all, qi_all, ki_all

    def _get_pre_tiled_plan(self):
        plan = getattr(self, "_pre_tiled_plan", None)
        if plan is not None:
            return plan
        NH, NKV, MT = self.NH, self.NKV, self.step.MT
        base_k = NH * 8
        base_v = base_k + NKV * 8
        base_g = base_v + NKV * 8
        base_qi = base_g + NH * 8
        base_ki = base_qi + 16
        C = ttnn.CoreCoord

        def _crs_from_coords(coords):
            return ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in coords})

        if NH <= 6 and MT <= 9:
            q_coords = [C(h, mt) for mt in range(MT) for h in range(NH)]
            k_coords = [C(NH, mt) for mt in range(MT)]
            qi_coords = [C(NH + 1 + h, mt) for mt in range(MT) for h in range(4)]
            vki_coords = [C(mt, MT) for mt in range(MT)]
            crs_q = ttnn.CoreRangeSet({ttnn.CoreRange(C(0, 0), C(NH - 1, MT - 1))})
            crs_k = ttnn.CoreRangeSet({ttnn.CoreRange(C(NH, 0), C(NH, MT - 1))})
            crs_qk = ttnn.CoreRangeSet({ttnn.CoreRange(C(0, 0), C(NH, MT - 1))})
            crs_qi = ttnn.CoreRangeSet({ttnn.CoreRange(C(NH + 1, 0), C(NH + 4, MT - 1))})
            crs_vki = ttnn.CoreRangeSet({ttnn.CoreRange(C(0, MT), C(MT - 1, MT))})
            crs_all = ttnn.CoreRangeSet({
                ttnn.CoreRange(C(0, 0), C(NH + 4, MT - 1)),
                ttnn.CoreRange(C(0, MT), C(MT - 1, MT)),
            })
        else:
            gx, gy = int(self.grid.x), int(self.grid.y)
            flat = [C(x, y) for y in range(gy) for x in range(gx)]
            n_q = MT * NH
            n_k = MT
            n_qi = MT * 4
            n_vki = min(MT, len(flat) - (n_q + n_k + n_qi))
            assert n_vki >= 1, (NH, MT, len(flat))
            q_coords = flat[0:n_q]
            k_coords = flat[n_q:n_q + n_k]
            qi_coords = flat[n_q + n_k:n_q + n_k + n_qi]
            vki_coords = flat[n_q + n_k + n_qi:n_q + n_k + n_qi + n_vki]
            crs_q = _crs_from_coords(q_coords)
            crs_k = _crs_from_coords(k_coords)
            crs_qk = _crs_from_coords(q_coords + k_coords)
            crs_qi = _crs_from_coords(qi_coords)
            crs_vki = _crs_from_coords(vki_coords)
            crs_all = _crs_from_coords(q_coords + k_coords + qi_coords + vki_coords)

        rta_q, rta_k, rta_qi, rta_vki = (ttnn.RuntimeArgs() for _ in range(4))
        idx = 0
        for mt in range(MT):
            for h in range(NH):
                c = q_coords[idx]
                idx += 1
                rta_q[c.x][c.y] = [mt, h * 8, (h * MT + mt) * 8]
        for mt, c in enumerate(k_coords):
            rta_k[c.x][c.y] = [mt, base_k, mt * 8]
        idx = 0
        for mt in range(MT):
            for h in range(4):
                c = qi_coords[idx]
                idx += 1
                rta_qi[c.x][c.y] = [mt, base_qi + h * 4, h]
        n_vki = len(vki_coords)
        per = MT // n_vki
        rem = MT % n_vki
        mt_cur = 0
        for i, c in enumerate(vki_coords):
            cnt = per + (1 if i < rem else 0)
            rta_vki[c.x][c.y] = [mt_cur, cnt]
            mt_cur += cnt

        plan = dict(
            crs_q=crs_q, crs_k=crs_k, crs_qk=crs_qk, crs_qi=crs_qi, crs_vki=crs_vki, crs_all=crs_all,
            rta_q=rta_q, rta_k=rta_k, rta_qi=rta_qi, rta_vki=rta_vki,
            base_v=base_v, base_g=base_g, base_ki=base_ki,
        )
        self._pre_tiled_plan = plan
        return plan

    def _run_pre_tiled(self, qkv):
        """Wave 9D 1-wave full-tile QKV+QI+V+KI pre-processing (32 tok/tile, zero gpk, zero 64B scatter!)."""
        cfg = self.lb._pre_cfg
        plan = self._get_pre_tiled_plan()
        NH, NKV, M, M_PAD, N_SG = self.NH, self.NKV, self.M, self.step.M_PAD, self.step.N_SG
        src_xt = int(qkv.shape[-1]) // 32

        kv_mc = L1 if M <= 32 else DRAM
        qi_mc = L1 if N_SG <= 8 else DRAM
        q_tiled = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, M_PAD, 256]), ttnn.bfloat16, TILE, self.mesh, kv_mc)
        k_all = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NKV, M_PAD, 256]), ttnn.bfloat16, TILE, self.mesh, kv_mc)
        v_all = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NKV, M_PAD, 256]), ttnn.bfloat16, TILE, self.mesh, kv_mc)
        qi_all = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N_SG, 32, 128]), ttnn.bfloat16, TILE, self.mesh, qi_mc)
        ki_all = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M_PAD, 128]), ttnn.bfloat16, TILE, self.mesh, kv_mc)

        acc_q = _acc(qkv, cfg["wq"], self.step.cos256, self.step.sin256, cfg["ones"], q_tiled)
        acc_k = _acc(qkv, cfg["wk"], self.step.cos256, self.step.sin256, cfg["ones"], k_all)
        acc_qi = _acc(qkv, cfg["wiq"], self.step.cos256, self.step.sin256, cfg["ones"], qi_all)
        acc_vki = _acc(qkv, v_all, ki_all)

        cra_q = [qkv.buffer_address(), cfg["wq"].buffer_address(), self.step.cos256.buffer_address(),
                 self.step.sin256.buffer_address(), cfg["ones"].buffer_address(), q_tiled.buffer_address()]
        cra_k = [qkv.buffer_address(), cfg["wk"].buffer_address(), self.step.cos256.buffer_address(),
                 self.step.sin256.buffer_address(), cfg["ones"].buffer_address(), k_all.buffer_address()]
        cra_qi = [qkv.buffer_address(), cfg["wiq"].buffer_address(), self.step.cos256.buffer_address(),
                  self.step.sin256.buffer_address(), cfg["ones"].buffer_address(), qi_all.buffer_address()]
        cra_vki = [qkv.buffer_address(), v_all.buffer_address(), ki_all.buffer_address(),
                   int(plan["base_v"]), int(plan["base_ki"])]

        dm_src = f"{_KDIR_IDX}/qsa_qkv_pre_tiled_dm.cpp"
        cp_src = f"{_KDIR_IDX}/qsa_qkv_pre_tiled_compute.cpp"
        kd = lambda src_f, crs, ct, rt, cra, cfg_d: ttnn.KernelDescriptor(
            kernel_source=src_f, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, common_runtime_args=cra, config=cfg_d,
        )
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        kernels = [
            kd(dm_src, plan["crs_q"],   [0, 0, 8, src_xt] + acc_q,   plan["rta_q"],   cra_q,   ttnn.ReaderConfigDescriptor()),
            kd(dm_src, plan["crs_q"],   [1, 0, 8, src_xt] + acc_q,   plan["rta_q"],   cra_q,   ttnn.WriterConfigDescriptor()),
            kd(dm_src, plan["crs_k"],   [0, 0, 8, src_xt] + acc_k,   plan["rta_k"],   cra_k,   ttnn.ReaderConfigDescriptor()),
            kd(dm_src, plan["crs_k"],   [1, 0, 8, src_xt] + acc_k,   plan["rta_k"],   cra_k,   ttnn.WriterConfigDescriptor()),
            kd(dm_src, plan["crs_qi"],  [0, 1, 4, src_xt] + acc_qi,  plan["rta_qi"],  cra_qi,  ttnn.ReaderConfigDescriptor()),
            kd(dm_src, plan["crs_qi"],  [1, 1, 4, src_xt] + acc_qi,  plan["rta_qi"],  cra_qi,  ttnn.WriterConfigDescriptor()),
            kd(dm_src, plan["crs_vki"], [0, 2, 12, src_xt] + acc_vki, plan["rta_vki"], cra_vki, ttnn.ReaderConfigDescriptor()),
            kd(cp_src, plan["crs_qk"],  list(cfg["ct256"]), [], [], cc),
            kd(cp_src, plan["crs_qi"],  list(cfg["ct128"]), [], [], cc),
        ]
        cbs = _cb_list(plan["crs_all"], [
            (0, 12, 2048, ttnn.bfloat16), (1, 8, 2048, ttnn.bfloat16), (2, 4, 2048, ttnn.bfloat16),
            (3, 1, 2048, ttnn.bfloat16), (16, 8, 2048, ttnn.bfloat16),
            (24, 8, 4096, ttnn.float32), (25, 1, 4096, ttnn.float32),
            (26, 8, 4096, ttnn.float32), (27, 2, 4096, ttnn.float32),
        ])
        io = [qkv, cfg["wq"], cfg["wk"], cfg["wiq"], cfg["ones"], self.step.cos256, self.step.sin256,
              q_tiled, k_all, v_all, qi_all, ki_all]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return q_tiled, k_all, v_all, qi_all, ki_all

    def _get_pre_wr_ring_mt_plan(self):
        plan = getattr(self, "_pre_wr_ring_mt_plan", None)
        if plan is not None:
            return plan
        NH, NKV, MT, B, R = self.NH, self.NKV, self.step.MT, self.B, self.R
        assert NKV == 1 and (self.M % 32 == 0) and (32 % R == 0), (NKV, self.M, R)
        s_per_mt = 32 // R
        base_k = NH * 8
        base_v = base_k + NKV * 8
        base_g = base_v + NKV * 8
        base_qi = base_g + NH * 8
        base_ki = base_qi + 16
        C = ttnn.CoreCoord
        gx, gy = int(self.grid.x), int(self.grid.y)
        flat = [C(x, y) for y in range(gy) for x in range(gx)]

        def _crs_from_coords(coords):
            return ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in coords})

        n_q = MT * NH
        n_k = MT
        n_qi = MT * 4
        used = n_q + n_k + n_qi
        free = len(flat) - used
        assert free >= MT, f"Not enough cores for fused pre_wr_ring_mt: used={used}, total={len(flat)}"

        q_coords = flat[0:n_q]
        k_coords = flat[n_q:n_q + n_k]
        qi_coords = flat[n_q + n_k:used]

        rta_q, rta_k, rta_qi = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        idx = 0
        for mt in range(MT):
            for h in range(NH):
                c = q_coords[idx]
                idx += 1
                rta_q[c.x][c.y] = [mt, h * 8, (h * MT + mt) * 8]
        for mt, c in enumerate(k_coords):
            rta_k[c.x][c.y] = [mt, base_k, mt * s_per_mt, s_per_mt]
        idx = 0
        for mt in range(MT):
            for h in range(4):
                c = qi_coords[idx]
                idx += 1
                rta_qi[c.x][c.y] = [mt, base_qi + h * 4, h]

        split_vr = (free >= 2 * B)
        if split_vr:
            v_coords = flat[used:used + B]
            rg_coords = flat[used + B:used + 2 * B]
            rta_v, rta_rg = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for b in range(B):
                mt = (b * R) >> 5
                cv_c = v_coords[b]
                cr_c = rg_coords[b]
                rta_v[cv_c.x][cv_c.y] = [mt, b, 1]
                rta_rg[cr_c.x][cr_c.y] = [mt, b, 1]
            extra = dict(
                split_vr=True,
                crs_v=_crs_from_coords(v_coords),
                crs_rg=_crs_from_coords(rg_coords),
                rta_v=rta_v,
                rta_rg=rta_rg,
                max_nb_vr=1,
            )
        else:
            c_per_mt = min(s_per_mt, free // MT)
            assert c_per_mt >= 1, (s_per_mt, free, MT)
            n_vr = MT * c_per_mt
            vr_coords = flat[used:used + n_vr]
            rta_vr = ttnn.RuntimeArgs()
            max_nb_vr = 0
            per = s_per_mt // c_per_mt
            rem = s_per_mt % c_per_mt
            ci = 0
            for mt in range(MT):
                b_cur = mt * s_per_mt
                for sub in range(c_per_mt):
                    n_b = per + (1 if sub < rem else 0)
                    c = vr_coords[ci]
                    ci += 1
                    rta_vr[c.x][c.y] = [mt, b_cur, n_b]
                    b_cur += n_b
                    if n_b > max_nb_vr:
                        max_nb_vr = n_b
            extra = dict(
                split_vr=False,
                crs_vr=_crs_from_coords(vr_coords),
                rta_vr=rta_vr,
                max_nb_vr=max_nb_vr,
            )

        plan = dict(
            crs_q=_crs_from_coords(q_coords),
            crs_k=_crs_from_coords(k_coords),
            crs_qi=_crs_from_coords(qi_coords),
            rta_q=rta_q, rta_k=rta_k, rta_qi=rta_qi,
            s_per_mt=s_per_mt,
            base_v=base_v, base_g=base_g, base_ki=base_ki,
            **extra,
        )
        self._pre_wr_ring_mt_plan = plan
        return plan

    def _run_pre_wr_ring_mt(self, qkv):
        """R2-2c single-dispatch fused pre_tiled + kv_write_mt + ring_pack_mt (kills k_all, v_all, ki_all DRAM!)."""
        cfg = self.lb._pre_cfg
        plan = self._get_pre_wr_ring_mt_plan()
        NH, M, M_PAD, N_SG = self.NH, self.M, self.step.M_PAD, self.step.N_SG
        src_xt = int(qkv.shape[-1]) // 32
        max_blk = 1 if self.R <= 1 else (2 if self.R <= 4 else 3)
        slot_str = 1152

        kv_mc = L1 if M <= 32 else DRAM
        qi_mc = L1 if N_SG <= 8 else DRAM
        q_tiled = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, M_PAD, 256]), ttnn.bfloat16, TILE, self.mesh, kv_mc)
        qi_all = ttnn.allocate_tensor_on_device(ttnn.Shape([1, N_SG, 32, 128]), ttnn.bfloat16, TILE, self.mesh, qi_mc)

        dm_src = f"{_KDIR_IDX}/qsa_pre_wr_ring_mt_dm.cpp"
        cp_src = f"{_KDIR_IDX}/qsa_pre_wr_ring_mt_compute.cpp"
        kd = lambda src_f, crs, ct, rt, cra, cfg_d: ttnn.KernelDescriptor(
            kernel_source=src_f, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, common_runtime_args=cra, config=cfg_d,
        )
        cc_pre = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        cc_pk = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False)

        acc_q = _acc(qkv, cfg["wq"], self.step.cos256, self.step.sin256, cfg["ones"], q_tiled)
        acc_qi = _acc(qkv, cfg["wiq"], self.step.cos256, self.step.sin256, cfg["ones"], qi_all)
        acc_k_r = _acc(qkv, cfg["wk"], self.step.cos256, self.step.sin256, cfg["ones"])
        acc_k_w = _acc(self.step.pos_all_d, self.kv_store.k, self.step.pt_all)
        acc_v_w = _acc(self.step.pos_all_d, self.kv_store.v, self.step.pt_all)
        acc_rg = _acc(qkv, self.ring_all, self.lb.ikn_rm, self.step.bcs_all_d, self.step.pos_all_d, self.idx_store.k_pages, self.step.pt_all)

        cra_q = [qkv.buffer_address(), cfg["wq"].buffer_address(), self.step.cos256.buffer_address(),
                 self.step.sin256.buffer_address(), cfg["ones"].buffer_address(), q_tiled.buffer_address()]
        cra_qi = [qkv.buffer_address(), cfg["wiq"].buffer_address(), self.step.cos256.buffer_address(),
                  self.step.sin256.buffer_address(), cfg["ones"].buffer_address(), qi_all.buffer_address()]
        cra_k_r = [qkv.buffer_address(), cfg["wk"].buffer_address(), self.step.cos256.buffer_address(),
                   self.step.sin256.buffer_address(), cfg["ones"].buffer_address()]
        cra_k_w = [self.step.pos_all_d.buffer_address(), self.kv_store.k.buffer_address(), self.step.pt_all.buffer_address()]
        cra_v_w = [self.step.pos_all_d.buffer_address(), self.kv_store.v.buffer_address(), self.step.pt_all.buffer_address()]
        cra_rg = [qkv.buffer_address(), self.ring_all.buffer_address(), self.lb.ikn_rm.buffer_address(),
                  self.step.bcs_all_d.buffer_address(), self.step.pos_all_d.buffer_address(),
                  self.idx_store.k_pages.buffer_address(), self.step.pt_all.buffer_address()]

        kernels = [
            kd(dm_src, plan["crs_q"],  [0, 0, 8, src_xt] + acc_q,  plan["rta_q"],  cra_q,  ttnn.ReaderConfigDescriptor()),
            kd(dm_src, plan["crs_q"],  [1, 0, 8, src_xt] + acc_q,  plan["rta_q"],  cra_q,  ttnn.WriterConfigDescriptor()),
            kd(cp_src, plan["crs_q"],  [0] + list(cfg["ct256"]),   [],             [],     cc_pre),
            kd(dm_src, plan["crs_qi"], [0, 1, 4, src_xt] + acc_qi, plan["rta_qi"], cra_qi, ttnn.ReaderConfigDescriptor()),
            kd(dm_src, plan["crs_qi"], [1, 1, 4, src_xt] + acc_qi, plan["rta_qi"], cra_qi, ttnn.WriterConfigDescriptor()),
            kd(cp_src, plan["crs_qi"], [0] + list(cfg["ct128"]),   [],             [],     cc_pre),
            kd(dm_src, plan["crs_k"],  [0, 2, 8, src_xt] + acc_k_r, plan["rta_k"], cra_k_r, ttnn.ReaderConfigDescriptor()),
            kd(dm_src, plan["crs_k"],  [1, 2, self.R, self.kv_store.nb_max_4, PT_BYTES, self.step.pos_bytes] + acc_k_w,
               plan["rta_k"], cra_k_w, ttnn.WriterConfigDescriptor()),
            kd(cp_src, plan["crs_k"],  [1] + list(cfg["ct256"]),   [],             [],     cc_pre),
        ]

        pre_cb_specs = [
            (0, 8, TB16, ttnn.bfloat16), (1, 8, TB16, ttnn.bfloat16), (2, 4, TB16, ttnn.bfloat16),
            (3, 1, TB16, ttnn.bfloat16), (16, 8, TB16, ttnn.bfloat16),
            (24, 8, 4096, ttnn.float32), (25, 1, 4096, ttnn.float32),
            (26, 8, 4096, ttnn.float32), (27, 2, 4096, ttnn.float32),
        ]
        k_wr_work_b = self.step.pos_bytes + plan["s_per_mt"] * max_blk * slot_str
        k_cb_specs = pre_cb_specs + [
            (17, 8, TB8, ttnn.bfloat8_b),
            (4, 1, k_wr_work_b, ttnn.uint8),
            (5, 1, plan["s_per_mt"] * PT_BYTES, ttnn.uint32),
        ]
        cbs = (
            _cb_list(plan["crs_q"], pre_cb_specs)
            + _cb_list(plan["crs_qi"], pre_cb_specs)
            + _cb_list(plan["crs_k"], k_cb_specs)
        )

        rg_base_b = 8192 + 256 + self.step.pos_bytes + 4416
        if plan["split_vr"]:
            acc_v_r = _acc(qkv)
            cra_v_r = [qkv.buffer_address()]
            kernels.extend([
                kd(dm_src, plan["crs_v"], [0, 3, src_xt, int(plan["base_v"])] + acc_v_r,
                   plan["rta_v"], cra_v_r, ttnn.ReaderConfigDescriptor()),
                kd(dm_src, plan["crs_v"], [1, 3, self.R, self.kv_store.nb_max_4, PT_BYTES, self.step.pos_bytes] + acc_v_w,
                   plan["rta_v"], cra_v_w, ttnn.WriterConfigDescriptor()),
                kd(cp_src, plan["crs_v"], [2, 0, 0, 8], [], [], cc_pk),
                kd(dm_src, plan["crs_rg"],
                   [0, 4, self.R, src_xt, int(plan["base_ki"]), PT_BYTES, self.step.pos_bytes, self.step.pk_off] + acc_rg,
                   plan["rta_rg"], cra_rg, ttnn.ReaderConfigDescriptor()),
            ])
            v_wr_work_b = self.step.pos_bytes + max_blk * slot_str
            cbs.extend(_cb_list(plan["crs_v"], [
                (0, 8, TB16, ttnn.bfloat16),
                (17, 8, TB8, ttnn.bfloat8_b),
                (4, 1, v_wr_work_b, ttnn.uint8),
                (5, 1, PT_BYTES, ttnn.uint32),
            ]))
            cbs.extend(_cb_list(plan["crs_rg"], [
                (6, 1, rg_base_b + 5120, ttnn.uint8),
                (7, 1, PT_BYTES, ttnn.uint32),
            ]))
        else:
            acc_vr_0 = _acc(qkv, self.step.pos_all_d, self.kv_store.v, self.step.pt_all)
            cra_vr_0 = [qkv.buffer_address(), self.step.pos_all_d.buffer_address(),
                        self.kv_store.v.buffer_address(), self.step.pt_all.buffer_address()]
            kernels.extend([
                kd(dm_src, plan["crs_vr"],
                   [0, 5, self.R, src_xt, int(plan["base_v"]), self.kv_store.nb_max_4, PT_BYTES, self.step.pos_bytes] + acc_vr_0,
                   plan["rta_vr"], cra_vr_0, ttnn.ReaderConfigDescriptor()),
                kd(dm_src, plan["crs_vr"],
                   [1, 5, self.R, src_xt, int(plan["base_ki"]), PT_BYTES, self.step.pos_bytes, self.step.pk_off] + acc_rg,
                   plan["rta_vr"], cra_rg, ttnn.WriterConfigDescriptor()),
                kd(cp_src, plan["crs_vr"], [2, 0, 0, 8], [], [], cc_pk),
            ])
            max_nb = plan["max_nb_vr"]
            vr_wr_work_b = self.step.pos_bytes + max_nb * max_blk * slot_str
            cbs.extend(_cb_list(plan["crs_vr"], [
                (0, 8, TB16, ttnn.bfloat16),
                (17, 8, TB8, ttnn.bfloat8_b),
                (4, 1, vr_wr_work_b, ttnn.uint8),
                (5, 1, max_nb * PT_BYTES, ttnn.uint32),
                (6, 1, rg_base_b + max_nb * 5120, ttnn.uint8),
                (7, 1, max_nb * PT_BYTES, ttnn.uint32),
            ]))

        io = [
            qkv, cfg["wq"], cfg["wk"], cfg["wiq"], cfg["ones"],
            self.step.cos256, self.step.sin256,
            self.step.pos_all_d, self.step.pt_all,
            self.ring_all, self.lb.ikn_rm, self.step.bcs_all_d,
            q_tiled, qi_all, self.kv_store.k, self.kv_store.v, self.idx_store.k_pages,
        ]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return q_tiled, qi_all

    def _run_write_mt(self, k_all, v_all):
        """1-dispatch blk4 KV write across ALL B <= 32 streams."""
        crs, rta = self._wr_mt_geom
        io = [k_all, v_all, self.step.pos_all_d, self.kv_store.k, self.kv_store.v, self.step.pt_all]
        acc_ct = _acc(*io)
        ct_base = [self.R, self.B, self.NKV, self.kv_store.nb_max_4, 0, PT_BYTES, self.step.pos_bytes, self.step.MT]
        cra = [t.buffer_address() for t in io]
        kd_r = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_write_decode_blk4_mt_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[0] + ct_base + acc_ct,
            runtime_args=rta, common_runtime_args=cra, config=ttnn.ReaderConfigDescriptor(),
        )
        kd_w = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_write_decode_blk4_mt_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[1] + ct_base + acc_ct,
            runtime_args=rta, common_runtime_args=cra, config=ttnn.WriterConfigDescriptor(),
        )
        kd_c = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_write_decode_blk4_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[], runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False),
        )
        cbs = _cb_list(crs, [
            (0, 8, TB16, ttnn.bfloat16),
            (1, 8, TB8, ttnn.bfloat8_b),
            (2, 1, 3 * 1152 + self.step.pos_bytes, ttnn.uint8),
            (3, 1, PT_BYTES, ttnn.uint32),
        ])
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd_r, kd_w, kd_c], semaphores=[], cbs=cbs))

    def _run_ring_mt(self, ki_all):
        """1-dispatch indexer ring + mean4 + RMSNorm + RoPE64 + bf8 patch across ALL B <= 32 streams."""
        crs, rta = self._rg_mt_geom
        io = [ki_all, self.ring_all, self.lb.ikn_rm, self.step.bcs_all_d, self.step.pos_all_d, self.idx_store.k_pages, self.step.pt_all]
        cra = [t.buffer_address() for t in io]
        kd = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_idx_ring_pack_mt_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[self.R, PT_BYTES, self.step.pos_bytes, self.step.pk_off] + _acc(*io),
            runtime_args=rta, common_runtime_args=cra, config=ttnn.ReaderConfigDescriptor(),
        )
        cbs = _cb_list(crs, [(0, 1, 24576, ttnn.uint8), (1, 1, PT_BYTES, ttnn.uint32)])
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs))

    def _get_idx_qmcast_rta(self):
        rta = getattr(self, "_idx_qmcast_rta", None)
        if rta is not None:
            return rta
        gi = self._gi
        gx, gy = gi["gx"], gi["gy"]

        def phys(x, y):
            c = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            return c.x, c.y

        pxs = [phys(x, 0)[0] for x in range(gx)]
        runs = []
        x0 = 0
        for x in range(1, gx):
            if pxs[x] != pxs[x - 1] + 1:
                runs.append((x0, x - 1))
                x0 = x
        runs.append((x0, gx - 1))
        rta = ttnn.RuntimeArgs()
        for lx0, lx1 in runs:
            rx0, ry0 = phys(lx0, 0)
            rx1, ry1 = phys(lx1, gy - 1)
            assert (rx1 - rx0) == (lx1 - lx0) and (ry1 - ry0) == (gy - 1), (
                f"Non-contiguous physical rect ({lx0},0)..({lx1},{gy-1}) -> ({rx0},{ry0})..({rx1},{ry1})"
            )
            n_dests = (lx1 - lx0 + 1) * gy - 1
            for y in range(gy):
                for x in range(lx0, lx1 + 1):
                    px, py = phys(x, y)
                    assert px == rx0 + (x - lx0) and py == ry0 + y
                    cid = y * gx + x
                    is_ldr = 1 if (x == lx0 and y == 0) else 0
                    rta[x][y] = [cid, is_ldr, rx0, ry0, rx0, ry0, rx1, ry1, n_dests]
        self._idx_qmcast_rta = rta
        return rta

    def _run_idx_topk_mt_pass(self, qi_all, out_blk, b0: int, w_b: int, row0: int, r_act: int):
        """110-core 1-pass Top-512 over up to 256 (or 512) rows (reads shared k_pages ONCE!)."""
        gi = self._gi
        topk = lidx.TOPB
        n_sg = (r_act + 7) // 8
        sg0 = row0 // 8
        use_anyhit = os.environ.get("Q4_IDX_ANYHIT", "0") == "1"
        use_fpu_fast = (os.environ.get("Q4_IDX_FPU_FAST", "0") == "1") or use_anyhit
        use_lofi = (os.environ.get("Q4_IDX_LOFI", "0") == "1") or (use_fpu_fast and os.environ.get("Q4_IDX_FPU_HIFI2", "0") != "1")
        use_fast_scan = (os.environ.get("Q4_IDX_FAST_SCAN", "0") == "1") or use_fpu_fast
        use_qmcast = (os.environ.get("Q4_IDX_QMCAST", "1") == "1") or use_anyhit
        use_kl_adapt = os.environ.get("Q4_IDX_KL_ADAPT", "1") == "1"
        use_merge_110c = (os.environ.get("Q4_IDX_MERGE_110C", "0") == "1") and (self.step.merge_xy110_d is not None)
        use_idx_opt3 = os.environ.get("Q4_IDX_OPT3", "0") == "1"
        use_div_stripe = os.environ.get("Q4_IDX_DIV_STRIPE", "1") == "1"
        use_c_opt = (os.environ.get("Q4_IDX_C_OPT", "0") == "1") and use_fpu_fast
        _fpu_min_k_env = os.environ.get("Q4_IDX_FPU_MIN_K", "").strip()
        _kl_env = os.environ.get("Q4_IDX_KL", "")
        idx_kl = int(_kl_env) if _kl_env else (12 if use_kl_adapt else 32)
        assert 8 <= idx_kl <= 32, f"Q4_IDX_KL={idx_kl} must be in [8, 32]"
        dm_defs = []
        if use_fast_scan:
            dm_defs.append(("IDX_FAST_SCAN", "1"))
        if use_fpu_fast:
            dm_defs.append(("IDX_FPU_FAST", "1"))
        if use_anyhit:
            dm_defs.append(("IDX_ANYHIT", "1"))
        if use_qmcast:
            dm_defs.append(("IDX_QMCAST", "1"))
        if use_kl_adapt:
            dm_defs.append(("IDX_KL_ADAPT", "1"))
        if use_merge_110c:
            dm_defs.append(("IDX_MERGE_110C", "1"))
        if use_idx_opt3:
            dm_defs.append(("IDX_OPT3", "1"))
        if use_div_stripe:
            dm_defs.append(("IDX_DIV_STRIPE", "1"))
        if use_c_opt:
            dm_defs.append(("IDX_C_OPT", "1"))
        if _fpu_min_k_env:
            dm_defs.append(("IDX_FPU_MIN_K_OV", str(int(_fpu_min_k_env)) + "u"))
        if idx_kl != 32:
            dm_defs.append(("IDX_KL", str(idx_kl)))
        cmp_defs = []
        if use_fpu_fast:
            cmp_defs.append(("IDX_FPU_FAST", "1"))
        if use_anyhit:
            cmp_defs.append(("IDX_ANYHIT", "1"))
        if use_qmcast:
            cmp_defs.append(("IDX_QMCAST", "1"))
        if use_idx_opt3:
            cmp_defs.append(("IDX_OPT3", "1"))
        if use_c_opt:
            cmp_defs.append(("IDX_C_OPT", "1"))
        if _fpu_min_k_env:
            cmp_defs.append(("IDX_FPU_MIN_K_OV", str(int(_fpu_min_k_env)) + "u"))
        dual_merge = (r_act > 64)
        mxy_d = self.step.merge_xy110_d if use_merge_110c else self.step.merge_xy_d
        io = [qi_all, self.idx_store.k_pages, self.step.vlen_all_d, out_blk, self.step.pt_all, mxy_d]
        if use_fpu_fast:
            io.append(gi["eye_bf8"])
        acc_ct = _acc(*io)
        base_cta = [int(r_act), int(self.R), int(w_b), int(n_sg), gi["nc"], int(topk), PT_BYTES, self.step.vlen_bytes]
        crta = [t.buffer_address() for t in io[:6]] + [int(b0), int(sg0), int(row0), int(row0)]
        if use_fpu_fast:
            crta.append(gi["eye_bf8"].buffer_address())

        rta_k0 = self._get_idx_qmcast_rta() if use_qmcast else gi["rta_cid"]
        k0 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_idx_topk_mt_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=gi["crs110"], compile_time_args=[0] + base_cta + acc_ct,
            runtime_args=rta_k0, common_runtime_args=crta, defines=dm_defs, config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_idx_topk_mt_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=gi["crs110"], compile_time_args=[1] + base_cta + acc_ct,
            runtime_args=gi["rta_cid"], common_runtime_args=crta, defines=dm_defs, config=ttnn.WriterConfigDescriptor(),
        )
        kc = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_idx_topk_mt_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=gi["crs110"], compile_time_args=[lidx.SCALE_BITS, int(n_sg)],
            runtime_args=[], defines=cmp_defs, config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi if use_lofi else ttnn.MathFidelity.HiFi2,
                fp32_dest_acc_en=(False if use_fpu_fast else (not use_lofi)),
                math_approx_mode=False,
            ),
        )
        pt_tot_b = w_b * PT_BYTES
        n_sg_lo = (n_sg + 1) // 2
        n_sg_hi = n_sg - n_sg_lo
        r_lo = min(n_sg_lo * 8, r_act)
        r_hi = r_act - r_lo
        merge_w = gi["nc"] if use_merge_110c else 64
        mxy_bytes = 1024 if use_merge_110c else 512
        n_mpass_lo = (r_lo + merge_w - 1) // merge_w
        n_mpass_hi = ((r_hi + merge_w - 1) // merge_w) if r_hi > 0 else 0
        meta_b = self.step.vlen_bytes + mxy_bytes + 64
        m_mult = (n_mpass_lo + n_mpass_hi) if dual_merge else 1
        out_mult = 2 if dual_merge else 1
        row_txb = idx_kl * 8
        heap_bk_off = (idx_kl * 2 + 31) & ~31
        heap_stride = (heap_bk_off + idx_kl * 4 + 63) & ~63
        cb_k_tiles = 48 if use_fpu_fast else 32
        cb_specs = [
            (0, n_sg * 4, TB16, ttnn.bfloat16),
            (1, cb_k_tiles, TB8, ttnn.bfloat8_b),
            (2, 1, 64, ttnn.uint32),
            (3, 1, meta_b, ttnn.uint8),
            (4, 1, pt_tot_b, ttnn.uint32),
            (5, 1, r_act * row_txb, ttnn.uint8),
            (6, 1, m_mult * gi["nc"] * row_txb, ttnn.uint8),
            (7, 1, out_mult * topk * 8, ttnn.uint32),
            (8, 1, r_act * heap_stride, ttnn.uint8),
            (16, max(8, min(16, n_sg_lo) * 4), TB16, ttnn.bfloat16),
        ]
        if use_fpu_fast:
            cb_specs.append((9, n_sg, TB16, ttnn.bfloat16))
            cb_specs.append((10, 1, TB8, ttnn.bfloat8_b))
        if n_sg_hi > 0:
            cb_specs.append((17, max(8, min(16, n_sg_hi) * 4), TB16, ttnn.bfloat16))
        cbs = _cb_list(gi["crs110"], cb_specs)
        n_sems = m_mult + (2 if use_qmcast else 0)
        sems = [ttnn.SemaphoreDescriptor(id=s_i, core_ranges=gi["crs110"], initial_value=0) for s_i in range(n_sems)]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=sems, cbs=cbs))

    def _use_idx_sp4(self) -> bool:
        if os.environ.get("Q4_IDX_SP4", "1") != "1":
            return False
        sp4_min_m = int(os.environ.get("Q4_IDX_SP4_MIN_M", "32"))
        return (
            self._gi["nd"] == 4
            and self.step.n_waves == 1
            and self.B >= 4
            and (self.B % 4 == 0)
            and (self.M % 32 == 0)
            and self.M >= sp4_min_m
        )

    def _get_idx_ag4(self):
        ag4 = getattr(self.step, "_idx_ag4", None)
        if ag4 is None:
            from fl_ccl4 import RingAG4
            ag4 = RingAG4(self.mesh)
            self.step._idx_ag4 = ag4
        return ag4

    def _run_idx_topk_mt_sp4(self, qi_all):
        """4-card row-sharded (SP4) 110-core Lightning Indexer + RingAG4 RM gather (100% bit-exact!)."""
        gi = self._gi
        assert gi["nd"] == 4 and self.B % 4 == 0 and self.M % 32 == 0
        topk = lidx.TOPB
        w_b_loc = self.B // 4
        r_loc = self.M // 4
        n_sg_loc = r_loc // 8
        assert n_sg_loc >= 1 and r_loc == n_sg_loc * 8

        blk_ids_loc = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, r_loc, topk]), ttnn.uint32, RM, self.mesh, DRAM
        )

        use_anyhit = os.environ.get("Q4_IDX_ANYHIT", "0") == "1"
        use_fpu_fast = (os.environ.get("Q4_IDX_FPU_FAST", "0") == "1") or use_anyhit
        use_lofi = (os.environ.get("Q4_IDX_LOFI", "0") == "1") or (use_fpu_fast and os.environ.get("Q4_IDX_FPU_HIFI2", "0") != "1")
        use_fast_scan = (os.environ.get("Q4_IDX_FAST_SCAN", "0") == "1") or use_fpu_fast
        use_qmcast = (os.environ.get("Q4_IDX_QMCAST", "1") == "1") or use_anyhit
        use_kl_adapt = os.environ.get("Q4_IDX_KL_ADAPT", "1") == "1"
        use_merge_110c = (os.environ.get("Q4_IDX_MERGE_110C", "0") == "1") and (self.step.merge_xy110_d is not None)
        use_idx_opt3 = os.environ.get("Q4_IDX_OPT3", "0") == "1"
        use_div_stripe = os.environ.get("Q4_IDX_DIV_STRIPE", "1") == "1"
        use_c_opt = (os.environ.get("Q4_IDX_C_OPT", "0") == "1") and use_fpu_fast
        _fpu_min_k_env = os.environ.get("Q4_IDX_FPU_MIN_K", "").strip()
        _kl_env = os.environ.get("Q4_IDX_KL", "")
        idx_kl = int(_kl_env) if _kl_env else (12 if use_kl_adapt else 32)
        assert 8 <= idx_kl <= 32, f"Q4_IDX_KL={idx_kl} must be in [8, 32]"

        dm_defs = []
        if use_fast_scan:
            dm_defs.append(("IDX_FAST_SCAN", "1"))
        if use_fpu_fast:
            dm_defs.append(("IDX_FPU_FAST", "1"))
        if use_anyhit:
            dm_defs.append(("IDX_ANYHIT", "1"))
        if use_qmcast:
            dm_defs.append(("IDX_QMCAST", "1"))
        if use_kl_adapt:
            dm_defs.append(("IDX_KL_ADAPT", "1"))
        if use_merge_110c:
            dm_defs.append(("IDX_MERGE_110C", "1"))
        if use_idx_opt3:
            dm_defs.append(("IDX_OPT3", "1"))
        if use_div_stripe:
            dm_defs.append(("IDX_DIV_STRIPE", "1"))
        if use_c_opt:
            dm_defs.append(("IDX_C_OPT", "1"))
        if _fpu_min_k_env:
            dm_defs.append(("IDX_FPU_MIN_K_OV", str(int(_fpu_min_k_env)) + "u"))
        if idx_kl != 32:
            dm_defs.append(("IDX_KL", str(idx_kl)))

        cmp_defs = []
        if use_fpu_fast:
            cmp_defs.append(("IDX_FPU_FAST", "1"))
        if use_anyhit:
            cmp_defs.append(("IDX_ANYHIT", "1"))
        if use_qmcast:
            cmp_defs.append(("IDX_QMCAST", "1"))
        if use_idx_opt3:
            cmp_defs.append(("IDX_OPT3", "1"))
        if use_c_opt:
            cmp_defs.append(("IDX_C_OPT", "1"))
        if _fpu_min_k_env:
            cmp_defs.append(("IDX_FPU_MIN_K_OV", str(int(_fpu_min_k_env)) + "u"))

        dual_merge = (r_loc > 64)
        mxy_d = self.step.merge_xy110_d if use_merge_110c else self.step.merge_xy_d
        io = [qi_all, self.idx_store.k_pages, self.step.vlen_all_d, blk_ids_loc, self.step.pt_all, mxy_d]
        if use_fpu_fast:
            io.append(gi["eye_bf8"])
        acc_ct = _acc(*io)
        base_cta = [int(r_loc), int(self.R), int(w_b_loc), int(n_sg_loc), gi["nc"], int(topk), PT_BYTES, self.step.vlen_bytes]
        rta_k0 = self._get_idx_qmcast_rta() if use_qmcast else gi["rta_cid"]

        pt_tot_b = w_b_loc * PT_BYTES
        n_sg_lo = (n_sg_loc + 1) // 2
        n_sg_hi = n_sg_loc - n_sg_lo
        r_lo = min(n_sg_lo * 8, r_loc)
        r_hi = r_loc - r_lo
        merge_w = gi["nc"] if use_merge_110c else 64
        mxy_bytes = 1024 if use_merge_110c else 512
        n_mpass_lo = (r_lo + merge_w - 1) // merge_w
        n_mpass_hi = ((r_hi + merge_w - 1) // merge_w) if r_hi > 0 else 0
        meta_b = self.step.vlen_bytes + mxy_bytes + 64
        m_mult = (n_mpass_lo + n_mpass_hi) if dual_merge else 1
        out_mult = 2 if dual_merge else 1
        row_txb = idx_kl * 8
        heap_bk_off = (idx_kl * 2 + 31) & ~31
        heap_stride = (heap_bk_off + idx_kl * 4 + 63) & ~63
        cb_k_tiles = 48 if use_fpu_fast else 32
        cb_specs = [
            (0, n_sg_loc * 4, TB16, ttnn.bfloat16),
            (1, cb_k_tiles, TB8, ttnn.bfloat8_b),
            (2, 1, 64, ttnn.uint32),
            (3, 1, meta_b, ttnn.uint8),
            (4, 1, pt_tot_b, ttnn.uint32),
            (5, 1, r_loc * row_txb, ttnn.uint8),
            (6, 1, m_mult * gi["nc"] * row_txb, ttnn.uint8),
            (7, 1, out_mult * topk * 8, ttnn.uint32),
            (8, 1, r_loc * heap_stride, ttnn.uint8),
            (16, max(8, min(16, n_sg_lo) * 4), TB16, ttnn.bfloat16),
        ]
        if use_fpu_fast:
            cb_specs.append((9, n_sg_loc, TB16, ttnn.bfloat16))
            cb_specs.append((10, 1, TB8, ttnn.bfloat8_b))
        if n_sg_hi > 0:
            cb_specs.append((17, max(8, min(16, n_sg_hi) * 4), TB16, ttnn.bfloat16))
        cbs = _cb_list(gi["crs110"], cb_specs)
        n_sems = m_mult + (2 if use_qmcast else 0)

        io_dts = [ttnn.get_device_tensors(t) for t in io]
        cmp_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi if use_lofi else ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=(False if use_fpu_fast else (not use_lofi)),
            math_approx_mode=False,
        )

        mesh_pd = ttnn.MeshProgramDescriptor()
        for rank in range(4):
            b0_r = rank * w_b_loc
            sg0_r = rank * n_sg_loc
            row0_vlen_r = rank * r_loc
            crta_r = [io_dts[k][rank].buffer_address() for k in range(6)] + [b0_r, sg0_r, row0_vlen_r, 0]
            if use_fpu_fast:
                crta_r.append(io_dts[6][rank].buffer_address())
            k0 = ttnn.KernelDescriptor(
                kernel_source=f"{_KDIR_IDX}/qsa_idx_topk_mt_dm.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=gi["crs110"], compile_time_args=[0] + base_cta + acc_ct,
                runtime_args=rta_k0, common_runtime_args=crta_r, defines=dm_defs, config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=f"{_KDIR_IDX}/qsa_idx_topk_mt_dm.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=gi["crs110"], compile_time_args=[1] + base_cta + acc_ct,
                runtime_args=gi["rta_cid"], common_runtime_args=crta_r, defines=dm_defs, config=ttnn.WriterConfigDescriptor(),
            )
            kc = ttnn.KernelDescriptor(
                kernel_source=f"{_KDIR_IDX}/qsa_idx_topk_mt_compute.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=gi["crs110"], compile_time_args=[lidx.SCALE_BITS, int(n_sg_loc)],
                runtime_args=[], defines=cmp_defs, config=cmp_cfg,
            )
            sems_r = [ttnn.SemaphoreDescriptor(id=s_i, core_ranges=gi["crs110"], initial_value=0) for s_i in range(n_sems)]
            mc_r = ttnn.MeshCoordinate(0, rank)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = ttnn.ProgramDescriptor(
                kernels=[k0, k1, kc], semaphores=sems_r, cbs=cbs,
            )

        ttnn.generic_op(io, mesh_pd)
        ag4 = self._get_idx_ag4()
        blk_ids_all = ag4.ag_rm_u32(blk_ids_loc)
        del blk_ids_loc
        return blk_ids_all

    def _run_gather_mt_pass(self, blk_ids_all, b0: int, w_b: int, row0: int, r_act: int):
        """Dual-NOC blk4 gather across up to 128 rows (65c default, or 110c stream-split with Q4_GATH_110C=1)."""
        use_110c = os.environ.get("Q4_GATH_110C", "0") == "1"
        if use_110c:
            nc = self._gi["nc"]
            crs = self._gi["crs110"]
            rta = self._gi["rta_cid"]
            n_rgrp = 8 if w_b >= 8 else (4 if w_b >= 4 else (2 if w_b >= 2 else 1))
        else:
            nc = self._gather_nc
            crs = self._gather_crs
            rta = self._gather_rta
            n_rgrp = 1
        io = [self.kv_store.k, self.kv_store.v, blk_ids_all, self.step.pos_all_d, self.step.k_gather, self.step.v_gather, self.step.pt_all]
        acc_ct = _acc(*io)
        ct_base = [int(r_act), int(self.R), int(w_b), self.NKV, self.kv_store.nb_max_4, int(nc), PT_BYTES, self.step.pos_bytes, int(n_rgrp)]
        cra = [t.buffer_address() for t in io] + [int(b0), int(row0), int(row0), int(row0)]

        k0 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_sparse_gather_blk4_mt_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[0] + ct_base + acc_ct,
            runtime_args=rta, common_runtime_args=cra, config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_sparse_gather_blk4_mt_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[1] + ct_base + acc_ct,
            runtime_args=rta, common_runtime_args=cra, config=ttnn.WriterConfigDescriptor(),
        )
        work_b = 24 * TB8
        meta_b = r_act * 64 + self.step.pos_bytes
        cache_b = 64 * 4 + 64 * TB8
        pt_tot_b = w_b * PT_BYTES
        cb_specs = [
            (0, 1, work_b, ttnn.uint8), (1, 1, meta_b, ttnn.uint8),
            (2, 1, work_b, ttnn.uint8), (3, 1, meta_b, ttnn.uint8),
            (6, 1, pt_tot_b, ttnn.uint32), (7, 1, pt_tot_b, ttnn.uint32),
        ]
        if r_act > 1:
            cb_specs.extend([(4, 1, cache_b, ttnn.uint8), (5, 1, cache_b, ttnn.uint8)])
        cbs = _cb_list(crs, cb_specs)
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k0, k1], semaphores=[], cbs=cbs))

    def _get_direct_sdpa_plan(self, default_k_chunk_ov: int = 0):
        k_chunk_ov = int(os.environ.get("Q4_DIRECT_SDPA_KCHUNK", str(default_k_chunk_ov)))
        plans = getattr(self, "_direct_sdpa_plans", None)
        if plans is None:
            plans = {}
            self._direct_sdpa_plans = plans
        plan = plans.get(k_chunk_ov)
        if plan is not None:
            return plan
        B = self.B
        if B == 1:
            P = 64
        elif 96 % B == 0 and (96 // B) >= 1:
            P = min(64, 96 // B)
        else:
            P = max(1, min(64, self._gi["nc"] // B))
        if k_chunk_ov in (1, 2, 4):
            k_chunk_t = k_chunk_ov
        else:
            k_chunk_t = 4 if P <= 6 else (2 if P <= 12 else 1)
        sq_t = 1 if self.R <= 4 else 2
        n_cores = B * P
        crs, cores = lkv._grid_cores(n_cores)
        phys_xy = []
        for c in cores:
            wc = self.mesh.worker_core_from_logical_core(c)
            phys_xy.append((wc.x, wc.y))
        rta_dm = ttnn.RuntimeArgs()
        rta_cmp = ttnn.RuntimeArgs()
        for b in range(B):
            for p_id in range(P):
                c = cores[b * P + p_id]
                if p_id > 0:
                    par_p = p_id - (p_id & -p_id)
                    par_x, par_y = phys_xy[b * P + par_p]
                else:
                    par_x, par_y = 0, 0
                cxy = []
                for rnd in range(6):
                    stride = 1 << rnd
                    if (p_id & (2 * stride - 1)) == 0 and (p_id + stride) < P:
                        cx, cy = phys_xy[b * P + p_id + stride]
                    else:
                        cx, cy = 0, 0
                    cxy.extend([cx, cy])
                rta_dm[c.x][c.y] = [b, p_id, par_x, par_y] + cxy
                rta_cmp[c.x][c.y] = [p_id]
        scale_bits = struct.unpack("<I", struct.pack("<f", float(self.qsa.scale)))[0]
        plan = dict(P=P, k_chunk_t=k_chunk_t, sq_t=sq_t, crs=crs, rta_dm=rta_dm, rta_cmp=rta_cmp, scale_bits=scale_bits)
        plans[k_chunk_ov] = plan
        return plan

    def _run_direct_blk4_sdpa(self, q_dec, blk_ids, pos_d, pos_bytes: int, out_mc):
        """100% exact fused direct-blk4 stream-deduped sparse SDPA (replaces gather_mt + paged_sdpa + slice/concat)."""
        plan = self._get_direct_sdpa_plan()
        P = plan["P"]
        k_chunk_t = plan["k_chunk_t"]
        sq_t = plan["sq_t"]
        crs = plan["crs"]

        attn = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.M, self.NH, 256]), ttnn.bfloat16, TILE, self.mesh, out_mc)
        io = [q_dec, self.kv_store.k, self.kv_store.v, blk_ids, pos_d, self.step.pt_all, attn]
        acc_ct = _acc(*io)
        dm_cta_base = [int(self.R), int(self.NH), int(P), int(k_chunk_t), int(self.kv_store.nb_max_4), PT_BYTES, int(pos_bytes)]
        cra = [t.buffer_address() for t in io]

        use_lofi = os.environ.get("Q4_DIRECT_SDPA_LOFI", "0") == "1"
        _r2f_env = os.environ.get("Q4_DIRECT_SDPA_R2_FAST", "0").lower()
        use_r2_fast = (self.B >= 16 and self.R >= 4) if _r2f_env == "auto" else (_r2f_env == "1")
        _opt_env = os.environ.get("Q4_DIRECT_SDPA_OPT", "0").lower()
        use_opt = ((self.B >= 8) if _opt_env == "auto" else (_opt_env == "1")) or use_r2_fast
        opt_defs = []
        if use_opt:
            opt_defs.append(("DIRECT_SDPA_OPT", "1"))
        if use_r2_fast:
            opt_defs.append(("DIRECT_SDPA_R2_FAST", "1"))

        k0 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_direct_blk4_sdpa_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[0] + dm_cta_base + acc_ct,
            runtime_args=plan["rta_dm"], common_runtime_args=cra, defines=opt_defs, config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_direct_blk4_sdpa_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[1] + dm_cta_base + acc_ct,
            runtime_args=plan["rta_dm"], common_runtime_args=cra, defines=opt_defs, config=ttnn.WriterConfigDescriptor(),
        )
        kc = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_LONGKV}/qsa_direct_blk4_sdpa_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[int(sq_t), int(k_chunk_t), int(plan["scale_bits"])],
            runtime_args=plan["rta_cmp"], defines=opt_defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi if use_lofi else ttnn.MathFidelity.HiFi2,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
            ),
        )

        def _a64(n):
            return (n + 63) & ~63

        max_u = self.R * lidx.TOPB + 16
        ht_sz = 1024 if self.R <= 1 else (4096 if self.R <= 2 else (8192 if self.R <= 4 else 16384))
        ublk_b = (64 + _a64(max_u * 4) + _a64(max_u * 4) + _a64(pos_bytes)
                  + _a64(PT_BYTES) + _a64(self.R * 2048) + _a64(max_u * 4) + _a64(ht_sz * 2))
        tmp_k_b = (32 * TB8) if use_r2_fast else (16 * TB8)
        tmp_v_b = max(16 * TB16, 32 * TB8) if use_r2_fast else (max(8 * TB16, 16 * TB8) if use_opt else (8 * TB16))

        cb_specs = [
            (0,  sq_t * 8,          TB16, ttnn.bfloat16),
            (1,  sq_t * 8,          TB16, ttnn.bfloat16),
            (2,  2 * k_chunk_t * 8, TB8,  ttnn.bfloat8_b),
            (3,  2 * k_chunk_t * 8, TB8,  ttnn.bfloat8_b),
            (4,  2 * sq_t * k_chunk_t, TB16, ttnn.bfloat16),
            (5,  1,                 TB16, ttnn.bfloat16),
            (6,  1,                 64,   ttnn.uint32),
            (7,  1,                 ublk_b, ttnn.uint8),
            (8,  1,                 tmp_k_b, ttnn.uint8),
            (9,  1,                 tmp_v_b, ttnn.uint8),
            (16, k_chunk_t,         TB16, ttnn.bfloat16),
            (17, k_chunk_t,         TB16, ttnn.bfloat16),
            (18, sq_t,              TB16, ttnn.bfloat16),
            (19, sq_t,              TB16, ttnn.bfloat16),
            (20, sq_t,              TB16, ttnn.bfloat16),
            (21, sq_t,              TB16, ttnn.bfloat16),
            (22, 1,                 TB16, ttnn.bfloat16),
            (23, 1,                 TB16, ttnn.bfloat16),
            (24, sq_t * 8,          TB16, ttnn.bfloat16),
            (25, sq_t * 8,          TB16, ttnn.bfloat16),
            (26, sq_t * 10,         TB16, ttnn.bfloat16),
            (27, sq_t * 10,         TB16, ttnn.bfloat16),
        ]
        cbs = _cb_list(crs, cb_specs)
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
        ]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=sems, cbs=cbs))
        return attn

    def _get_shmcast_sdpa_plan(self, g_m: int, default_k_chunk_ov: int = 0):
        k_chunk_ov = int(os.environ.get("Q4_DIRECT_SDPA_KCHUNK", str(default_k_chunk_ov)))
        plans = getattr(self, "_shmcast_sdpa_plans", None)
        if plans is None:
            plans = {}
            self._shmcast_sdpa_plans = plans
        key = (int(g_m), int(k_chunk_ov))
        plan = plans.get(key)
        if plan is not None:
            return plan
        B = self.B
        assert g_m in (4, 8) and B >= g_m and (B % g_m == 0), (B, g_m)
        n_grp = B // g_m
        gx, gy = int(self.grid.x), int(self.grid.y)
        C = ttnn.CoreCoord

        def phys(x, y):
            wc = self.mesh.worker_core_from_logical_core(C(x, y))
            return int(wc.x), int(wc.y)

        rects = []
        if g_m == 8:
            assert gy >= 8, gy
            for x in range(gx):
                rects.append([C(x, y) for y in range(8)])
        else:
            assert gy >= 8, gy
            for x in range(gx):
                rects.append([C(x, y) for y in range(4)])
                rects.append([C(x, y) for y in range(4, 8)])
            pxs = [phys(x, 0)[0] for x in range(gx)]
            x_runs = []
            x0 = 0
            for x in range(1, gx):
                if pxs[x] != pxs[x - 1] + 1:
                    x_runs.append((x0, x - 1))
                    x0 = x
            x_runs.append((x0, gx - 1))
            for y in range(8, gy):
                for lx0, lx1 in x_runs:
                    cx = lx0
                    while cx + 4 - 1 <= lx1:
                        rects.append([C(cx + i, y) for i in range(4)])
                        cx += 4

        P = min(64, len(rects) // n_grp)
        assert P >= 1, f"Not enough {g_m}-core rects ({len(rects)}) for B={B} (n_grp={n_grp})"
        if k_chunk_ov in (2, 4):
            k_chunk_t = k_chunk_ov
        else:
            k_chunk_t = 4 if P <= 6 else 2
        sq_t = 1 if self.R <= 4 else 2

        core_of = {}
        phys_of = {}
        rect_info = {}
        used_coords = []
        for grp in range(n_grp):
            for p_id in range(P):
                rc = rects[grp * P + p_id]
                pxy = [phys(c.x, c.y) for c in rc]
                xs = [p[0] for p in pxy]
                ys = [p[1] for p in pxy]
                rx0, rx1 = min(xs), max(xs)
                ry0, ry1 = min(ys), max(ys)
                assert (rx1 - rx0 + 1) * (ry1 - ry0 + 1) == g_m and len(set(pxy)) == g_m, (
                    f"Non-contiguous SHMCAST rect: {rc} -> {pxy}"
                )
                rect_info[(grp, p_id)] = (rx0, ry0, rx1, ry1, pxy)
                for g_id in range(g_m):
                    b = grp * g_m + g_id
                    core_of[(b, p_id)] = rc[g_id]
                    phys_of[(b, p_id)] = pxy[g_id]
                    used_coords.append(rc[g_id])

        crs = ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in used_coords})
        rta_dm = ttnn.RuntimeArgs()
        rta_cmp = ttnn.RuntimeArgs()
        for grp in range(n_grp):
            grp_b0 = grp * g_m
            for p_id in range(P):
                rx0, ry0, rx1, ry1, pxy = rect_info[(grp, p_id)]
                gxy_flat = [v for xy in pxy for v in xy]
                for g_id in range(g_m):
                    b = grp_b0 + g_id
                    c = core_of[(b, p_id)]
                    if p_id > 0:
                        par_p = p_id - (p_id & -p_id)
                        par_x, par_y = phys_of[(b, par_p)]
                    else:
                        par_x, par_y = 0, 0
                    cxy = []
                    for rnd in range(6):
                        stride = 1 << rnd
                        if (p_id & (2 * stride - 1)) == 0 and (p_id + stride) < P:
                            cx, cy = phys_of[(b, p_id + stride)]
                        else:
                            cx, cy = 0, 0
                        cxy.extend([cx, cy])
                    rta_dm[c.x][c.y] = [b, p_id, par_x, par_y] + cxy + [grp_b0, g_id, rx0, ry0, rx1, ry1] + gxy_flat
                    rta_cmp[c.x][c.y] = [p_id]

        scale_bits = struct.unpack("<I", struct.pack("<f", float(self.qsa.scale)))[0]
        plan = dict(P=P, G_M=g_m, k_chunk_t=k_chunk_t, sq_t=sq_t, crs=crs, rta_dm=rta_dm, rta_cmp=rta_cmp, scale_bits=scale_bits)
        plans[key] = plan
        return plan

    def _run_direct_blk4_sdpa_shmcast(self, q_tiled, qkv, blk_ids, pos_d, pos_bytes: int, out_mc, g_m: int):
        """R3-2b Shared-Prefix Cross-Stream KV Multicast SDPA V2 (bit-exact, zero KV bit shrink, exact HiFi2!)."""
        plan = self._get_shmcast_sdpa_plan(g_m=g_m, default_k_chunk_ov=4)
        P = plan["P"]
        k_chunk_t = plan["k_chunk_t"]
        sq_t = plan["sq_t"]
        crs = plan["crs"]

        src_xt = int(qkv.shape[-1]) // 32
        base_g = (self.NH + 2 * self.NKV) * 8
        o_mt = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.M, self.NH * 256]), ttnn.bfloat16, TILE, self.mesh, out_mc)
        io = [q_tiled, self.kv_store.k, self.kv_store.v, blk_ids, pos_d, self.step.pt_all, qkv, o_mt]
        acc_ct = _acc(*io)
        dm_cta_base = [
            int(self.R), int(self.NH), int(P), int(k_chunk_t), int(self.kv_store.nb_max_4),
            PT_BYTES, int(pos_bytes), int(self.step.MT), int(src_xt), int(base_g), int(g_m),
        ]
        cra = [t.buffer_address() for t in io]
        use_lofi = os.environ.get("Q4_DIRECT_SDPA_LOFI", "0") == "1"
        use_v2_opt2 = os.environ.get("Q4_SDPA_V2_OPT2", "1") == "1"
        use_v2_exp_approx = os.environ.get("Q4_SDPA_V2_EXP_APPROX", "0") == "1"
        v2_defs = [("SDPA_V2_FAST", "1")]
        if use_v2_opt2:
            v2_defs.append(("SDPA_V2_OPT2", "1"))
        if use_v2_exp_approx:
            v2_defs.append(("SDPA_V2_EXP_APPROX", "1"))
        use_full_sync = bool(k_chunk_t == 4)

        k0 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_direct_blk4_sdpa_shmcast_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[0] + dm_cta_base + acc_ct,
            runtime_args=plan["rta_dm"], common_runtime_args=cra, defines=v2_defs, config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_direct_blk4_sdpa_shmcast_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[1] + dm_cta_base + acc_ct,
            runtime_args=plan["rta_dm"], common_runtime_args=cra, defines=v2_defs, config=ttnn.WriterConfigDescriptor(),
        )
        kc = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_direct_blk4_sdpa_v2_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[int(sq_t), int(k_chunk_t), int(plan["scale_bits"])],
            runtime_args=plan["rta_cmp"], defines=v2_defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi if use_lofi else ttnn.MathFidelity.HiFi2,
                fp32_dest_acc_en=True,
                dst_full_sync_en=use_full_sync,
                math_approx_mode=False,
            ),
        )

        def _a64(n):
            return (n + 63) & ~63

        max_my_u = self.R * lidx.TOPB + 16
        max_sh_u = (2048 if self.R <= 4 else 3072) if g_m <= 4 else (3072 if self.R <= 4 else 4096)
        max_tot = max_sh_u + max_my_u + 64
        my_ht_sz = 1024 if self.R <= 1 else (2048 if self.R <= 2 else (4096 if self.R <= 4 else 8192))
        u_ht_sz = 8192 if (g_m * self.R <= 16) else (16384 if (g_m * self.R <= 32) else 32768)
        max_u_all = u_ht_sz // 2
        ublk_b = (
            256
            + _a64(max_tot * 4)
            + _a64(max_tot * 4)
            + _a64(pos_bytes)
            + _a64(g_m * PT_BYTES)
            + _a64(g_m * self.R * 2048)
            + _a64(max_my_u * 4)
            + _a64(max_my_u * 4)
            + _a64(my_ht_sz * 2)
            + _a64(max_u_all * 4)
            + _a64(max_u_all * 2)
            + _a64(u_ht_sz * 2)
        )
        tmp_k_b = 32 * TB8
        tmp_v_b = max(32 * TB8, self.NH * 16 * self.R * 32)

        cb_p_tiles = (sq_t * k_chunk_t) if (use_v2_opt2 and k_chunk_t == 4) else k_chunk_t
        cb_alpha_tiles = sq_t if (use_v2_opt2 and k_chunk_t == 4) else 1
        cb_specs = [
            (0,  sq_t * 8,             TB16, ttnn.bfloat16),
            (1,  sq_t * 8,             TB16, ttnn.bfloat16),
            (2,  2 * k_chunk_t * 8,    TB8,  ttnn.bfloat8_b),
            (3,  2 * k_chunk_t * 8,    TB8,  ttnn.bfloat8_b),
            (4,  2 * sq_t * k_chunk_t, TB16, ttnn.bfloat16),
            (5,  1,                    TB16, ttnn.bfloat16),
            (6,  1,                    64,   ttnn.uint32),
            (7,  1,                    ublk_b, ttnn.uint8),
            (8,  1,                    tmp_k_b, ttnn.uint8),
            (9,  1,                    tmp_v_b, ttnn.uint8),
            (16, k_chunk_t,            TB16, ttnn.bfloat16),
            (17, cb_p_tiles,           TB16, ttnn.bfloat16),
            (18, sq_t,                 TB16, ttnn.bfloat16),
            (19, sq_t,                 TB16, ttnn.bfloat16),
            (20, sq_t,                 TB16, ttnn.bfloat16),
            (21, sq_t,                 TB16, ttnn.bfloat16),
            (22, 1,                    TB16, ttnn.bfloat16),
            (23, cb_alpha_tiles,       TB16, ttnn.bfloat16),
            (24, sq_t * 8,             TB16, ttnn.bfloat16),
            (25, sq_t * 8,             TB16, ttnn.bfloat16),
            (26, sq_t * 10,            TB16, ttnn.bfloat16),
            (27, sq_t * 10,            TB16, ttnn.bfloat16),
        ]
        cbs = _cb_list(crs, cb_specs)
        sems = [ttnn.SemaphoreDescriptor(id=s_i, core_ranges=crs, initial_value=0) for s_i in range(10)]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=sems, cbs=cbs))
        return o_mt

    def _run_direct_blk4_sdpa_v2(self, q_tiled, qkv, blk_ids, pos_d, pos_bytes: int, out_mc):
        """Wave 9D fused direct-blk4 SDPA + sigmoid(G) + direct o_mt [1, 1, M, NH*256] (eliminates gpk, attn, attnpo!)."""
        use_v2_fast = os.environ.get("Q4_SDPA_V2_FAST", "1") == "1"
        use_shmcast = os.environ.get("Q4_SDPA_V2_SHMCAST", "0") == "1"
        if use_shmcast and use_v2_fast:
            g_m = int(os.environ.get("Q4_SDPA_SHMCAST_G", "4"))
            if g_m in (4, 8) and self.B >= g_m and (self.B % g_m == 0) and int(self.grid.y) >= 8:
                return self._run_direct_blk4_sdpa_shmcast(q_tiled, qkv, blk_ids, pos_d, pos_bytes, out_mc, g_m=g_m)
        default_kc = (4 if self.B >= 8 else (2 if self.B >= 4 else 0)) if use_v2_fast else (2 if self.B >= 16 else 0)
        plan = self._get_direct_sdpa_plan(default_k_chunk_ov=default_kc)
        P = plan["P"]
        k_chunk_t = plan["k_chunk_t"]
        sq_t = plan["sq_t"]
        crs = plan["crs"]

        src_xt = int(qkv.shape[-1]) // 32
        base_g = (self.NH + 2 * self.NKV) * 8
        o_mt = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.M, self.NH * 256]), ttnn.bfloat16, TILE, self.mesh, out_mc)
        io = [q_tiled, self.kv_store.k, self.kv_store.v, blk_ids, pos_d, self.step.pt_all, qkv, o_mt]
        acc_ct = _acc(*io)
        dm_cta_base = [
            int(self.R), int(self.NH), int(P), int(k_chunk_t), int(self.kv_store.nb_max_4),
            PT_BYTES, int(pos_bytes), int(self.step.MT), int(src_xt), int(base_g),
        ]
        cra = [t.buffer_address() for t in io]
        use_lofi = os.environ.get("Q4_DIRECT_SDPA_LOFI", "0") == "1"
        use_v2_opt2 = os.environ.get("Q4_SDPA_V2_OPT2", "1") == "1"
        use_v2_dm_opt = os.environ.get("Q4_SDPA_V2_DM_OPT", "0") == "1"
        use_v2_exp_approx = os.environ.get("Q4_SDPA_V2_EXP_APPROX", "0") == "1"
        use_v2_posted_sort = os.environ.get("Q4_SDPA_V2_POSTED_SORT", "0") == "1"
        v2_defs = [("SDPA_V2_FAST", "1")] if use_v2_fast else []
        if use_v2_opt2:
            v2_defs.append(("SDPA_V2_OPT2", "1"))
        if use_v2_dm_opt:
            v2_defs.append(("SDPA_V2_DM_OPT", "1"))
        if use_v2_exp_approx:
            v2_defs.append(("SDPA_V2_EXP_APPROX", "1"))
        if use_v2_posted_sort:
            v2_defs.append(("SDPA_V2_POSTED_SORT", "1"))
        use_full_sync = bool(use_v2_fast and k_chunk_t == 4)

        k0 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_direct_blk4_sdpa_v2_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[0] + dm_cta_base + acc_ct,
            runtime_args=plan["rta_dm"], common_runtime_args=cra, defines=v2_defs, config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_direct_blk4_sdpa_v2_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[1] + dm_cta_base + acc_ct,
            runtime_args=plan["rta_dm"], common_runtime_args=cra, defines=v2_defs, config=ttnn.WriterConfigDescriptor(),
        )
        kc = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_IDX}/qsa_direct_blk4_sdpa_v2_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[int(sq_t), int(k_chunk_t), int(plan["scale_bits"])],
            runtime_args=plan["rta_cmp"], defines=v2_defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi if use_lofi else ttnn.MathFidelity.HiFi2,
                fp32_dest_acc_en=True,
                dst_full_sync_en=use_full_sync,
                math_approx_mode=False,
            ),
        )

        def _a64(n):
            return (n + 63) & ~63

        max_u = self.R * lidx.TOPB + 16
        split_dd = use_v2_fast and (P > 1)
        if split_dd:
            ht_sz = 512 if self.R <= 1 else (1024 if self.R <= 2 else (2048 if self.R <= 4 else 4096))
        else:
            ht_sz = 1024 if self.R <= 1 else (2048 if self.R <= 2 else (4096 if self.R <= 4 else 8192))
        hdr_b = 128 if use_v2_fast else 64
        ublk_b = (hdr_b + _a64(max_u * 4) + _a64(max_u * 4) + _a64(pos_bytes)
                  + _a64(PT_BYTES) + _a64(self.R * 2048) + _a64(max_u * 4) + _a64(ht_sz * 2))
        tmp_k_b = 32 * TB8
        tmp_v_b = max(32 * TB8, self.NH * 16 * self.R * 32)

        cb_p_tiles = (sq_t * k_chunk_t) if (use_v2_opt2 and use_v2_fast and k_chunk_t == 4) else k_chunk_t
        cb_alpha_tiles = sq_t if (use_v2_opt2 and use_v2_fast and k_chunk_t == 4) else 1
        cb_specs = [
            (0,  sq_t * 8,             TB16, ttnn.bfloat16),
            (1,  sq_t * 8,             TB16, ttnn.bfloat16),
            (2,  2 * k_chunk_t * 8,    TB8,  ttnn.bfloat8_b),
            (3,  2 * k_chunk_t * 8,    TB8,  ttnn.bfloat8_b),
            (4,  2 * sq_t * k_chunk_t, TB16, ttnn.bfloat16),
            (5,  1,                    TB16, ttnn.bfloat16),
            (6,  1,                    64,   ttnn.uint32),
            (7,  1,                    ublk_b, ttnn.uint8),
            (8,  1,                    tmp_k_b, ttnn.uint8),
            (9,  1,                    tmp_v_b, ttnn.uint8),
            (16, k_chunk_t,            TB16, ttnn.bfloat16),
            (17, cb_p_tiles,           TB16, ttnn.bfloat16),
            (18, sq_t,                 TB16, ttnn.bfloat16),
            (19, sq_t,                 TB16, ttnn.bfloat16),
            (20, sq_t,                 TB16, ttnn.bfloat16),
            (21, sq_t,                 TB16, ttnn.bfloat16),
            (22, 1,                    TB16, ttnn.bfloat16),
            (23, cb_alpha_tiles,       TB16, ttnn.bfloat16),
            (24, sq_t * 8,             TB16, ttnn.bfloat16),
            (25, sq_t * 8,             TB16, ttnn.bfloat16),
            (26, sq_t * 10,            TB16, ttnn.bfloat16),
            (27, sq_t * 10,            TB16, ttnn.bfloat16),
        ]
        cbs = _cb_list(crs, cb_specs)
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
        ]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=sems, cbs=cbs))
        return o_mt

    def _post_mt(self, attn, gpk, out_mc=None):
        mc = out_mc if out_mc is not None else DRAM
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.M, self.NH * 256]), ttnn.bfloat16, TILE, self.mesh, mc)
        if os.environ.get('Q4_ATTNPO_MT_FAST', '0') == '1' and (self.M % 32 == 0):
            mt_n = self.M // 32
            crs_f = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, mt_n - 1))])
            rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for mt_i in range(mt_n):
                for j in range(8):
                    rr[j][mt_i] = [j, mt_i * 32]
                    rw[j][mt_i] = [j, mt_i]
            kd = lambda src, ct, rt, cra, cfg: ttnn.KernelDescriptor(
                kernel_source=f'{_KDIR_ATTNP}/{src}', source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs_f, compile_time_args=ct, runtime_args=rt, common_runtime_args=cra, config=cfg,
            )
            kernels = [
                kd('attnpo_mt_fast_reader.cpp', _acc(attn, gpk), rr, [attn.buffer_address(), gpk.buffer_address()], ttnn.ReaderConfigDescriptor()),
                kd('attnpo_mt_fast_writer.cpp', [self.NH] + _acc(out), rw, [out.buffer_address()], ttnn.WriterConfigDescriptor()),
                kd('attnpo8_compute.cpp', [32], [], [],
                   ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
            ]
            cbs = _cb_list(crs_f, [
                (0, 4, TB16, ttnn.bfloat16), (1, 4, TB16, ttnn.bfloat16), (2, self.NH, TB16, ttnn.bfloat16),
                (3, 1, TB16, ttnn.bfloat16), (16, 2, TB16, ttnn.bfloat16),
            ])
            ttnn.generic_op([attn, gpk, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
            return out
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for j, c in enumerate(self.post_cores):
            rr[c.x][c.y] = [j, attn.buffer_address(), gpk.buffer_address()]
            rw[c.x][c.y] = [j, out.buffer_address()]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR_ATTNP}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.rpost, compile_time_args=ct, runtime_args=rt, config=cfg,
        )
        kernels = [
            kd("attnpo8_reader.cpp", [self.M] + _acc(attn, gpk), rr, ttnn.ReaderConfigDescriptor()),
            kd("attnpo_mt_writer.cpp", [self.M, self.NH] + _acc(out), rw, ttnn.WriterConfigDescriptor()),
            kd("attnpo8_compute.cpp", [self.M], [],
               ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
        ]
        cbs = _cb_list(self.rpost, [
            (0, 2, TB16, ttnn.bfloat16), (1, 2, TB16, ttnn.bfloat16), (2, self.NH, TB16, ttnn.bfloat16),
            (3, 1, TB16, ttnn.bfloat16), (16, 2, TB16, ttnn.bfloat16),
        ])
        ttnn.generic_op([attn, gpk, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out

    def _get_mt_mm_cfg_1d(self, M, K, N):
        g = self.mesh.compute_with_storage_grid_size()
        mt, kt, nt = M // 32, K // 32, N // 32
        best_c, best_cx, best_cy = 0, g.x, g.y
        for c in range(min(g.x * g.y, nt), 0, -1):
            if nt % c == 0:
                for cx in range(min(c, g.x), 0, -1):
                    if c % cx == 0 and c // cx <= g.y:
                        best_c, best_cx, best_cy = c, cx, c // cx
                        break
                if best_c:
                    break
        if best_c >= 48:
            gx, gy, pcn = best_cx, best_cy, nt // best_c
        else:
            gx, gy = g.x, g.y
            pcn = (nt + gx * gy - 1) // (gx * gy)
        sh, sw = 1, 1
        for h_ in (4, 2, 1):
            if mt % h_ == 0:
                for w_ in (4, 2, 1):
                    if pcn % w_ == 0 and h_ * w_ <= 4:
                        sh, sw = h_, w_
                        break
                break
        bw = min(16, kt)
        while bw > 1 and (kt % bw or (2 * bw * (mt + pcn) + 2 * mt * pcn) * 2048 > 900000):
            bw -= 1
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
            in0_block_w=bw,
            out_subblock_h=sh,
            out_subblock_w=sw,
            out_block_h=mt,
            out_block_w=pcn,
            per_core_M=mt,
            per_core_N=pcn,
            fuse_batch=True,
            fused_activation=None,
            mcast_in0=True,
        )

    def _get_mt_mm_cfg(self, M, K, N):
        use_1d = os.environ.get("Q4_QSA_MM_1D", "0") == "1"
        key = (M, K, N, use_1d)
        pc = getattr(self, "_mt_mm_cfgs", {}).get(key)
        if pc is None:
            if not hasattr(self, "_mt_mm_cfgs"):
                self._mt_mm_cfgs = {}
            if use_1d:
                pc = self._get_mt_mm_cfg_1d(M, K, N)
            else:
                import mmcfg
                pc = mmcfg.cfg2d(self.mesh, M, K, N)
            self._mt_mm_cfgs[key] = pc
        return pc

    def __call__(self, x, in_sharded=False, out_sharded=False):
        """x [1, 1, M, H] (or width-sharded _qkv_dl.amc) -> [1, 1, M, H] via Sparse Top-2048 QSA (supports M=1..256)!"""
        if self.M > 32:
            w_qkv = self.qsa._pf_wall
            K_qkv, N_qkv = int(w_qkv.shape[-2]), int(w_qkv.shape[-1])
            x_in = x if len(x.shape) == 4 else ttnn.reshape(x, (1, 1, self.M, K_qkv))
            ckc_lofi = ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True,
            )
            qkv = ttnn.matmul(
                x_in, w_qkv, program_config=self._get_mt_mm_cfg(self.M, K_qkv, N_qkv),
                compute_kernel_config=ckc_lofi, dtype=ttnn.bfloat16, memory_config=DRAM,
            )
        else:
            dl = self.lb._qkv_dl
            xs = x if in_sharded else ttnn.to_memory_config(ttnn.reshape(x, (1, self.M, self.lb._H_in)), dl.amc)
            qkv = ttnn.linear(xs, dl.w, program_config=dl.pcfg, memory_config=dl.omc, compute_kernel_config=dl.ckc)

        use_direct = (
            ((os.environ.get("Q4_DIRECT_BLK4_SDPA", "0") == "1") or (os.environ.get("Q4_DIRECT_BLK4_SDPA", "0").lower() == "auto" and self.B >= 4))
            and self.NKV == 1
            and self.HD == 256
            and self.NH <= 8
            and (self.step.single_wave or self.step.n_waves == 1)
        )
        use_fast_pipe = (
            os.environ.get("Q4_QSA_FAST_PIPE", "0") == "1"
            and use_direct
            and self.step.single_wave
            and self.M > 32
            and (self.M % 32 == 0)
            and self.M <= 256
        )
        if use_fast_pipe:
            use_fuse_pwr = (
                os.environ.get("Q4_QSA_FUSE_PWR", "0") == "1"
                and self.NKV == 1
                and self.HD == 256
                and self.R in (1, 2, 4, 8)
                and (self.M % 32 == 0)
                and (self.B * self.R == self.M)
                and (self.lb.ikn_rm is not None)
            )
            if use_fuse_pwr:
                q_tiled, qi_all = self._run_pre_wr_ring_mt(qkv)
            else:
                q_tiled, k_all, v_all, qi_all, ki_all = self._run_pre_tiled(qkv)
                self._run_write_mt(k_all, v_all)
                self._run_ring_mt(ki_all)
                del k_all, v_all, ki_all
            if self._use_idx_sp4():
                blk_ids_all = self._run_idx_topk_mt_sp4(qi_all)
            else:
                blk_ids_all = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, self.M, lidx.TOPB]), ttnn.uint32, RM, self.mesh, DRAM
                )
                for b0, w_b, row0, r_act in self.step.waves:
                    self._run_idx_topk_mt_pass(qi_all, blk_ids_all, b0, w_b, row0, r_act)
            del qi_all
            o_mt = self._run_direct_blk4_sdpa_v2(
                q_tiled, qkv, blk_ids_all, self.step.pos_all_d, self.step.pos_bytes, out_mc=DRAM,
            )
            del q_tiled, qkv, blk_ids_all
            w_o = self.qsa.wo
            K_o, N_o = int(w_o.shape[-2]), int(w_o.shape[-1])
            o_4d = ttnn.reshape(o_mt, (1, 1, self.M, K_o))
            ckc_lofi = ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True,
            )
            mo = ttnn.matmul(
                o_4d, w_o, program_config=self._get_mt_mm_cfg(self.M, K_o, N_o),
                compute_kernel_config=ckc_lofi, dtype=ttnn.bfloat16, memory_config=DRAM,
            )
            del o_mt, o_4d
            return mo

        q_dec = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.M, self.NH, 256]), ttnn.bfloat16, TILE, self.mesh, DRAM)
        gpk = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.M, self.NH, 256]), ttnn.bfloat16, TILE, self.mesh, L1 if self.M <= 32 else DRAM)
        attn = None
        if self.step.single_wave:
            k_all, v_all, qi_all, ki_all = self._run_pre_mt(qkv, q_dec, gpk)
            self._run_write_mt(k_all, v_all)
            self._run_ring_mt(ki_all)
            del k_all, v_all, ki_all
            if use_direct and self._use_idx_sp4():
                blk_ids_all = self._run_idx_topk_mt_sp4(qi_all)
                del qi_all
                attn = self._run_direct_blk4_sdpa(
                    q_dec, blk_ids_all, self.step.pos_all_d, self.step.pos_bytes,
                    out_mc=L1 if self.M <= 32 else DRAM,
                )
                del blk_ids_all
            elif use_direct:
                blk_ids_all = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, self.M, lidx.TOPB]), ttnn.uint32, RM, self.mesh, L1 if self.M <= 32 else DRAM
                )
                for b0, w_b, row0, r_act in self.step.waves:
                    self._run_idx_topk_mt_pass(qi_all, blk_ids_all, b0, w_b, row0, r_act)
                del qi_all
                attn = self._run_direct_blk4_sdpa(
                    q_dec, blk_ids_all, self.step.pos_all_d, self.step.pos_bytes,
                    out_mc=L1 if self.M <= 32 else DRAM,
                )
                del blk_ids_all
            else:
                blk_ids_all = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, self.M, lidx.TOPB]), ttnn.uint32, RM, self.mesh, L1 if self.M <= 32 else DRAM
                )
                for b0, w_b, row0, r_act in self.step.waves:
                    self._run_idx_topk_mt_pass(qi_all, blk_ids_all, b0, w_b, row0, r_act)
                    self._run_gather_mt_pass(blk_ids_all, b0, w_b, row0, r_act)
                del qi_all, blk_ids_all
        else:
            for wi, (b0, w_b, row0, r_act) in enumerate(self.step.waves):
                k_w, v_w, qi_w, ki_w = self._run_pre_wave(qkv, q_dec, gpk, row0, r_act)
                pos_w = self.step.pos_w_d[wi]
                vlen_w = self.step.vlen_w_d[wi]
                bcs_w = self.step.bcs_w_d[wi]
                self._run_write_wave(k_w, v_w, pos_w, b0, w_b)
                self._run_ring_wave(ki_w, bcs_w, pos_w, b0, w_b)
                blk_ids_w = self._run_idx_topk_wave(qi_w, vlen_w, b0, w_b, r_act)
                if use_direct:
                    attn = self._run_direct_blk4_sdpa(
                        q_dec, blk_ids_w, pos_w, 64,
                        out_mc=L1 if self.M <= 32 else DRAM,
                    )
                else:
                    self._run_gather_wave(blk_ids_w, pos_w, b0, w_b, row0, r_act)
                del k_w, v_w, qi_w, ki_w, blk_ids_w

        del qkv
        if attn is None:
            if self.M <= 96:
                attn = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                    q_dec, self.step.k_gather, self.step.v_gather,
                    page_table_tensor=self.step.pt_gather,
                    is_causal=True,
                    cur_pos_tensor=self.step.curpos_gather,
                    scale=self.qsa.scale,
                    program_config=self.sdpa_cfg,
                    compute_kernel_config=self.sdpa_ckc,
                    memory_config=L1 if self.M <= 32 else DRAM,
                )
            else:
                parts = []
                for s0, s1, pt_sd, cp_sd in self.step.sdpa_slices:
                    qs_ = ttnn.slice(q_dec, [0, s0, 0, 0], [1, s1, self.NH, 256], memory_config=DRAM)
                    ap = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                        qs_, self.step.k_gather, self.step.v_gather,
                        page_table_tensor=pt_sd,
                        is_causal=True,
                        cur_pos_tensor=cp_sd,
                        scale=self.qsa.scale,
                        program_config=self.sdpa_cfg,
                        compute_kernel_config=self.sdpa_ckc,
                        memory_config=DRAM,
                    )
                    del qs_
                    parts.append(ap)
                attn = ttnn.concat(parts, dim=1, memory_config=DRAM)
                del parts
        del q_dec
        if self.M > 32:
            o_mt = self._post_mt(attn, gpk, out_mc=DRAM)
            del attn, gpk
            w_o = self.qsa.wo
            K_o, N_o = int(w_o.shape[-2]), int(w_o.shape[-1])
            o_4d = ttnn.reshape(o_mt, (1, 1, self.M, K_o))
            ckc_lofi = ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True,
            )
            mo = ttnn.matmul(
                o_4d, w_o, program_config=self._get_mt_mm_cfg(self.M, K_o, N_o),
                compute_kernel_config=ckc_lofi, dtype=ttnn.bfloat16, memory_config=DRAM,
            )
            del o_mt, o_4d
            return mo
        wod = self.qsa.wod
        o_sh = self._post_m32(attn, gpk, out_mc=wod.amc if wod is not None else None)
        del attn, gpk
        if wod is not None:
            mo = ttnn.linear(o_sh, wod.w, program_config=wod.pcfg, memory_config=wod.omc, compute_kernel_config=wod.ckc)
            del o_sh
            return mo if out_sharded else ttnn.reshape(ttnn.to_memory_config(mo, L1), (1, 1, self.M, -1))
        mo = ttnn.reshape(ttnn.matmul(o_sh, self.qsa.wo, compute_kernel_config=self.qsa.ckc), (1, 1, self.M, -1))
        del o_sh
        return mo

    def close(self):
        if getattr(self, "ring_all", None) is not None:
            try:
                ttnn.deallocate(self.ring_all)
            except Exception:
                pass
            self.ring_all = None
