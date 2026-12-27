# SPDX-License-Identifier: Apache-2.0
"""Q4_DF2_UNIFIED_MT=1 (default OFF): Unified Multi-Tile DFlash2 Verify Engine for B in {8, 12, 16, 32} (M = B*8 = 64, 96, 128, 256).

Eliminates GroupStateBankSparse tile-swapping completely: loads every dense weight (1.08 GB) and every
active MoE expert weight ONCE across all B streams in a single traced pass!
  - HC2: hc2mt_h2560 (84c, weights L1-resident across all MT=2..8 tiles)
  - GDN: 2D-mcast in_proj (ipds.w_il) -> GDNChain6BatchTurbo (1-op all B<=32 streams!) -> 2D-mcast out_proj
  - QSA: QSASparseVerifyBatch MT (single-wave Dual-RISC topk_mt + gather_mt + paged SDPA + attnpo_mt)
  - MoE + Shared:
      * MT==2 (M=64):  2x emmv_bf(M=32) + TPShared (fastest at M=64!)
      * MT>=3 (M=96,128,256): PfgMoE (LoFi native bf4_bf4, ZERO extra weight VRAM!) + fl_sh_pf.sh_forward (fused add!)
  - CCL: RingAG4 MT (1 Ethernet fabric sync per layer!)
  - PLE: DevPLE MT (ple_b4_dm.cpp MT, synchronized commit so zero H2D race!)
  - LMHead: fused on-card argmax per MT tile
  - Captures all 5 unified tap_bufs [1, 1, M, H] for 1-shot batched drafter append!
"""
from __future__ import annotations

import os
from typing import List, Sequence

import numpy as np
import torch

import flash_cfg as C_
import fl_qsa_sparse_batch as qsp

ENABLED = os.environ.get("Q4_DF2_UNIFIED_MT", "0") == "1"
TAP_LAYERS = tuple(C_.DF2_TAP_LAYERS)
_HERE = os.path.dirname(os.path.abspath(__file__))
_VERIFY_DEV_EMB_CACHE = {}


def _get_shared_dev_emb(dev, emb_table, rep_mapper):
    import ttnn
    try:
        import df2_fast_batch as _dfb
        cache = _dfb._DEV_EMB_CACHE
    except Exception:
        cache = _VERIFY_DEV_EMB_CACHE
    ckey = (id(dev), id(emb_table))
    ed = cache.get(ckey)
    if ed is None:
        ed = ttnn.from_torch(
            emb_table.to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep_mapper,
        )
        cache[ckey] = ed
    return ed


class DF2BatchVerifyMT:
    """Unified Multi-Tile DFlash2 Verify for B in {8, 12, 16, 32}, R = 8 (M = 64, 96, 128, 256)."""

    def __init__(
        self,
        model,
        lmh,
        sparse_mgr: qsp.Blk4PageManager,
        pfg_moe=None,
        B: int = 8,
        R: int = 8,
        gdn_hifi2: bool = True,
    ):
        import ttnn
        from flash_card import H, HC, E, K, ckc
        from flash_tp import HostPLE
        import fl_inproj, fl_dram, fl_hc, fl_bf4bf8, fl_gdnq6c_batch_turbo, mmcfg
        import bsfp4.wrapper.ink_emmv_q4 as emq4

        assert R in (2, 4, 8) and (B * R) in (64, 96, 128, 160, 192, 224, 256) and B <= 32, f"DF2BatchVerifyMT expects R in (2,4,8), M in 64..256 step 32, B<=32, got B={B}, R={R}"
        self.m = mdl = model
        self.mc = model.mc
        self.dev = dev = model.mc.mesh
        self.nd = C_.ND
        self._rep = ttnn.ReplicateTensorToMesh(dev)
        self.lmh = lmh
        self.sparse_mgr = sparse_mgr
        self.B = B
        self.R = R
        self.M = B * R
        self.MT = self.M // 32
        self.ckc = ckc()
        self._rt_lofi = (os.environ.get("Q4_RT_LOFI", "0") == "1")
        self._rt_mt_1d = (os.environ.get("Q4_RT_MT_1D", "0") == "1")
        self._rt_ckc = (
            ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
                fp32_dest_acc_en=True, packer_l1_acc=True,
            )
            if self._rt_lofi else self.ckc
        )
        self._gdn_mt_lofi = (os.environ.get("Q4_GDN_MT_LOFI", "0") == "1")
        self._gdn_mt_1d = (os.environ.get("Q4_GDN_MT_1D", "0") == "1")
        self._gdn_mt_bf16_dest = (os.environ.get("Q4_GDN_MT_BF16_DEST", "1") == "1")
        self._gdn_mt_o_l1 = (os.environ.get("Q4_GDN_MT_O_L1", "1") == "1")
        self._gdn_ckc = (
            ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
                fp32_dest_acc_en=(not self._gdn_mt_bf16_dest), packer_l1_acc=True,
            )
            if self._gdn_mt_lofi else self.ckc
        )
        self._ple_fast_mt = (os.environ.get("Q4_PLE_FAST_MT", "0") == "1")
        self.ckc_lofi = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True,
        )
        self.tap_map = {L: idx for idx, L in enumerate(TAP_LAYERS)}
        self._tap_hc_mean = (os.environ.get("Q4_DF2_TAP_HC_MEAN", "0") == "1")
        self.ple_layer = C_.PLE_LAYERS[0] if C_.PLE_LAYERS else 0
        self.dev_ple = self.ple_layer > 0
        self._mm_cfgs = {}
        self._mm_cfgs_1d = {}

        fl_inproj.build_all(mdl)
        fl_dram.build_opds(mdl)
        if not any(getattr(lay.get("mix"), "wod", None) is not None for lay in mdl.layers if lay["type"] == "full_attention"):
            fl_dram.build_wodram(mdl)

        for lay in mdl.layers:
            for k in ("gra", "grm"):
                if k in lay:
                    fl_hc.get(lay[k], dev)
        fl_hc.get(mdl.final, dev)

        # Build interleaved GDN in_proj weights ONCE (only ~191 MB total bf4 across 36L!) for 1-load MT matmuls
        for lay in mdl.layers:
            if lay["type"] == "linear_attention":
                ipds = lay["gq"].ipds
                if getattr(ipds, "w_il", None) is None:
                    ipds.w_il = ttnn.to_memory_config(ipds.w, ttnn.DRAM_MEMORY_CONFIG)

        # Multi-Tile Batched Sparse QSA (single-wave MT!)
        self.sparse_step = qsp.QSASparseStepBatch(
            dev, (mdl.cos_all, mdl.sin_all), B=B, R=R, nkv=max(1, C_.NKV // C_.ND), single_wave=True,
        )
        self.qsa_sparse = {}
        for L, lay in enumerate(mdl.layers):
            if lay["type"] == "full_attention":
                lb = lay["mix"]._long_bf8
                self.qsa_sparse[L] = qsp.QSASparseVerifyBatch(lb, self.sparse_step)

        # GDNChain6BatchTurbo (supports B <= 64, R = 8 natively!)
        self.gdn_b4 = {}
        self.gdn_turbo_st = {}
        self.gdn_meta = fl_gdnq6c_batch_turbo.GDNBatchMeta(dev, B=B)
        for L, lay in enumerate(mdl.layers):
            if lay["type"] == "linear_attention":
                gch = fl_gdnq6c_batch_turbo.GDNChain6BatchTurbo(lay["gq"], hifi2=gdn_hifi2)
                self.gdn_b4[L] = gch
                self.gdn_turbo_st[L] = fl_gdnq6c_batch_turbo.GDNBatchTurboState(dev, B=B, Nv=gch.Nv, R=R)

        # MoE: opt-in C1 Multi-Tile ExpertMMV_BF4BF8_MT (Q4_DF2_MT_EMMV=1, default OFF);
        # otherwise PfgMoE (LoFi native bf4_bf4) for M >= 96 and 2x emmv_bf(M=32) for M == 64!
        self.use_mt_emmv = (os.environ.get("Q4_DF2_MT_EMMV", "0") == "1") and (self.MT in (2, 3, 4, 8)) and (self.MT <= int(os.environ.get("Q4_DF2_MT_EMMV_MAX_MT", "8")))
        self.use_pfg_moe = (not self.use_mt_emmv) and (self.MT >= 3)
        self.pfg_moe = pfg_moe
        self.emmv_mt = None
        self.route_mt = None
        self.use_rt17_mt = False
        self.rt17_mt = None
        self.rt17_w = None
        self._rt_ids_mt = None
        self._rt_wts_mt = None
        self._moe_out_mt = None
        if self.use_mt_emmv:
            from bsfp4.wrapper.emmv_bf_mt import RouteMT, ExpertMMV_BF4BF8_MT
            tp_moe = 4 if (fl_bf4bf8.TP_MOE and self.nd == 4) else 1
            eff_ep = 1 if tp_moe > 1 else self.nd
            self.use_rt17_mt = (
                (os.environ.get("Q4_RT17_MT", "0") == "1")
                and (self.M in (32, 64, 128))
                and (H == 2560 and E == 512 and K == 10)
            )
            rt_mc = ttnn.DRAM_MEMORY_CONFIG if self.MT >= 8 else ttnn.L1_MEMORY_CONFIG
            if self.use_rt17_mt:
                from bsfp4.wrapper.rt17_mt import Router17MT, pack_router_weight_device
                self.rt17_mt = Router17MT(dev, M=self.M, K=K, H=H, E=E, out_bf16_rm=True)
                self.rt17_w = {}
                for L_rt, lay_rt in enumerate(mdl.layers):
                    if "router" in lay_rt:
                        self.rt17_w[L_rt] = pack_router_weight_device(
                            lay_rt["router"], dev, rep_mapper=self._rep, H=H, E=E,
                        )
                self._rt_ids_mt, self._rt_wts_mt = self.rt17_mt.alloc_outputs(memory_config=rt_mc)
            else:
                self.route_mt = RouteMT(dev, M=self.M, K=K, E_routed=E)
                self._rt_ids_mt, self._rt_wts_mt = self.route_mt.alloc_outputs(memory_config=rt_mc)
            self.emmv_mt = ExpertMMV_BF4BF8_MT(dev, mt=self.MT, ep_n=eff_ep, tp_moe=tp_moe, k=K)
            self._moe_out_mt = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
            )
        elif self.use_pfg_moe:
            assert self.pfg_moe is not None, "DF2BatchVerifyMT(B>=12) requires pfg_moe (pf.dm)"
            # Ensure native_w is wired for all 48 layers (ZERO extra VRAM!)
            for L, pool in enumerate(mdl.pools):
                if pool is not None and hasattr(pool, "native_w"):
                    self.pfg_moe._native_w[L] = pool.native_w
        else:
            self.rt8v = emq4.Route8Verify(dev, M=32, K=K, E_routed=E)
            self._rt_cfg = emq4.fast_router_mm_cfg(n_cols=E, k_dim=H, m_tiles=1)
            tp_moe = 4 if (fl_bf4bf8.TP_MOE and self.nd == 4) else 1
            eff_ep = 1 if tp_moe > 1 else self.nd
            self.emmv_bf = fl_bf4bf8.get_runner(dev, ep_n=eff_ep, k=K, tp_moe=tp_moe)

        # RingAG4 MT (1 fabric sync/layer!) + opt-in Lever C2 Q4_HC2MT_FUSE_AG4=1 (default OFF)
        self._ag4 = self.mc._get_ring_ag4() if self.nd == 4 else None
        self._fuse_hc2mt_ag4 = (os.environ.get("Q4_HC2MT_FUSE_AG4", "0") == "1") and (self.nd == 4) and (self._ag4 is not None)

        # HostPLE states + DevPLE MT persistent buffers (ALL allocated BEFORE trace capture!)
        self._ple_fast_v2 = (os.environ.get("Q4_PLE_FAST_V2", "1") == "1")
        self.ples = []
        if self.ple_layer > 0:
            p0 = mdl.ples[0]
            if os.environ.get("Q4_PLE_RAM_CACHE", "0") == "1":
                p0.warm_ram_cache()
            for _ in range(B):
                pe = HostPLE.__new__(HostPLE)
                pe.__dict__.update(p0.__dict__)
                pe.cbuf = torch.zeros_like(p0.cbuf)
                pe.hist = []
                self.ples.append(pe)
        self._ple_hist_lens = [0] * B
        self._ple_u16 = [torch.zeros(R, H, dtype=torch.bfloat16) for _ in range(B)]
        self._ple_u16_np = [t.view(torch.uint16).numpy() for t in self._ple_u16]
        self._ple_batch_mt = (
            (self._ple_fast_v2 or (os.environ.get('Q4_PLE_BATCH_MT', '0') == '1'))
            and (self.ple_layer > 0)
            and (self._ple_fast_v2 or (os.environ.get('Q4_PLE_RAM_CACHE', '0') == '1'))
        )
        self._ple_all_u16 = torch.zeros(self.M, H, dtype=torch.bfloat16) if self._ple_batch_mt else None
        self._ple_all_u16_np = self._ple_all_u16.view(torch.uint16).numpy() if self._ple_all_u16 is not None else None
        self._async_commit = os.environ.get('Q4_ASYNC_COMMIT', '0') == '1'

        DRAM, TILE, RM = ttnn.DRAM_MEMORY_CONFIG, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
        self._coalesce_h2d = (os.environ.get("Q4_COALESCE_H2D", "0") == "1")
        self._verify_dev_emb = (os.environ.get("Q4_VERIFY_DEV_EMB", "0") == "1")
        self._emb_gather_mt = (os.environ.get("Q4_EMB_GATHER_MT", "1") == "1")
        self._ple_bcast4 = (
            (os.environ.get("Q4_PLE_BCAST4", "1") == "1")
            and self.dev_ple
            and (len(self.ples) > 0 and self.ples[0].fp8)
        )
        self._ple_ovl = (
            (os.environ.get("Q4_DF2_PLE_OVL", "1") == "1")
            and self.dev_ple
            and (self.ple_layer > 0)
        )
        # Round 2 Lever R2-3 (all strictly opt-in, default OFF):
        self._final_fx_opt = (os.environ.get("Q4_FINAL_FX_OPT", "0") == "1")
        self._hc2mt_tap_fuse = (
            (os.environ.get("Q4_HC2MT_TAP_FUSE", "0") == "1")
            and self._tap_hc_mean
            and (os.environ.get("Q4_HC2MT_V4", "0") != "1")
        )
        self._ple_conv_fuse = (
            (os.environ.get("Q4_PLE_CONV_FUSE", "1") == "1")
            and self.dev_ple
            and self._ple_fast_mt
            and (H == 2560)
        )
        self._ple_gate_fuse = (
            (os.environ.get("Q4_PLE_GATE_FUSE", "0") == "1")
            and self.dev_ple
            and self._ple_fast_mt
            and (H == 2560)
        )
        self._emb_dev = None
        self._tok_ids_d = None
        self._tok_ids_h = None
        self._tok_ids_h_np = None
        self._tok_ids_mt = None
        self._tok_ids_borrowed = False
        self._emb_plan = None
        if self._emb_gather_mt or self._verify_dev_emb:
            # Reuse ALREADY-RESIDENT mdl.embed_dev (ZERO extra VRAM!) when present; else shared fallback.
            self._emb_dev = (
                mdl.embed_dev
                if getattr(mdl, "embed_dev", None) is not None
                else _get_shared_dev_emb(dev, mdl.embed, self._rep)
            )
            self._tok_ids_d = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.M]), ttnn.uint32, RM, dev, DRAM)
            self._tok_ids_h = torch.zeros(1, self.M, dtype=torch.int32)
            self._tok_ids_h_np = self._tok_ids_h[0].numpy()
            self._tok_ids_mt = ttnn.from_torch(self._tok_ids_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep)
            self._tok_ids_h[0, 0] = 12345
            try:
                _chk_id = ttnn.to_torch(ttnn.get_device_tensors(self._tok_ids_mt)[0])
                self._tok_ids_borrowed = (int(_chk_id.reshape(-1)[0]) == 12345)
            except Exception:
                self._tok_ids_borrowed = False
            self._tok_ids_h.zero_()
        self.h_in = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
        if self._emb_gather_mt:
            self._emb_plan = self._build_emb_gather_plan()
        self._ep_h2d_rm = (os.environ.get("Q4_EP_H2D_RM", "0") == "1")
        _ep_has_ple = (self.ple_layer > 0) and (not self._ple_bcast4) and (not self._ple_ovl)
        self._ep_in = (
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 2 if _ep_has_ple else 1, self.M, H]),
                ttnn.bfloat16, RM if self._ep_h2d_rm else TILE, dev, DRAM,
            )
            if (self._coalesce_h2d and not self._verify_dev_emb and not self._emb_gather_mt) else None
        )
        self._ep_host = (
            torch.empty((1, 2 if _ep_has_ple else 1, self.M, H), dtype=torch.bfloat16)
            if self._ep_in is not None else None
        )
        self._ep_has_ple = _ep_has_ple
        self.ple_emb = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)

        # Lever 3 (Q4_PLE_BCAST4=1): Card-0-only borrowed u8 RM H2D (320/640 KB) + bcast4_rm + 80/110c ple_u8_tilize_mt
        self._ple_u8_rm = None
        self._ple_u8_rm_c0 = None
        self._ple_u8_host = None
        self._ple_u8_host_np = None
        self._ple_u8_c0_mapper = None
        self._ple_u8_host_c0 = None
        self._ple_u8_borrowed = False
        self._ple_lut_d = None
        self._ple_u8_plan = None
        if self._ple_bcast4:
            ple0_u8 = self.ples[0]
            ple0_u8._ensure_c_ple()
            self._ple_u8_rm = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, self.M, H // 2]), ttnn.bfloat16, RM, dev, DRAM
            )
            self._ple_u8_host = torch.zeros(1, 1, self.M, H // 2, dtype=torch.bfloat16)
            self._ple_u8_host_np = self._ple_u8_host.view(torch.uint8).numpy().reshape(self.M, H)
            if self.nd == 4:
                # Separate MeshBuffer for Card-0-only non-uniform H2D (320/640 KB) so self._ple_u8_rm keeps full
                # 4-card coords for generic_op (non_uniform enqueue_write_tensor moves-from *mesh_buffer & narrows coords!).
                self._ple_u8_rm_c0 = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, self.M, H // 2]), ttnn.bfloat16, RM, dev, DRAM
                )
                self._ple_u8_c0_mapper = ttnn.create_mesh_mapper(
                    dev,
                    ttnn.MeshMapperConfig(
                        [ttnn.PlacementReplicate(), ttnn.PlacementReplicate()],
                        mesh_shape_override=ttnn.MeshShape(1, 1),
                    ),
                )
            else:
                self._ple_u8_rm_c0 = self._ple_u8_rm
                self._ple_u8_c0_mapper = self._rep
            self._ple_u8_host_c0 = ttnn.from_torch(
                self._ple_u8_host, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._ple_u8_c0_mapper
            )
            self._ple_u8_host_np[0, 0] = 0x5A
            self._ple_u8_host_np[0, 1] = 0x3C
            try:
                _chk_u8 = ttnn.to_torch(ttnn.get_device_tensors(self._ple_u8_host_c0)[0]).view(torch.uint8).reshape(-1)
                self._ple_u8_borrowed = (int(_chk_u8[0]) == 0x5A and int(_chk_u8[1]) == 0x3C)
            except Exception:
                self._ple_u8_borrowed = False
            self._ple_u8_host.zero_()
            lut_bf = torch.from_numpy(ple0_u8._lut_u16.copy()).view(torch.bfloat16).reshape(1, 1, 1, 256).contiguous()
            self._ple_lut_d = ttnn.from_torch(
                lut_bf, dtype=ttnn.bfloat16, layout=RM, device=dev, memory_config=DRAM, mesh_mapper=self._rep
            )
            self._ple_u8_plan = self._build_ple_u8_tilize_plan()

        # Lever 4 (Q4_DF2_PLE_OVL=1): 2-segment trace (_tid_l0 + _tid_rest) + Layer-0 CQ1 PLE overlap
        self._h_l0 = None
        self._ple_ovl_cq1 = False
        if self._ple_ovl:
            self._h_l0 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
            _fn_ncq = getattr(dev, "num_hw_cqs", None)
            if _fn_ncq is not None:
                try:
                    _ncq = int(_fn_ncq()) if callable(_fn_ncq) else int(_fn_ncq)
                except Exception:
                    _ncq = int(os.environ.get("FLASH_NCQ", "2" if os.environ.get("FLASH_SWAP_CQ1", "1") == "1" else "1"))
            else:
                _ncq = int(os.environ.get("FLASH_NCQ", "2" if os.environ.get("FLASH_SWAP_CQ1", "1") == "1" else "1"))
            self._ple_ovl_cq1 = (_ncq >= 2)
        self.tap_bufs = [
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
            for _ in TAP_LAYERS
        ]
        # Multi-tile LMHead amax buffers (mt=2,3,4 -> 1 load for M=64,96,128; mt=8 single-pass with Q4_LMH_MT8=1!) + 1x coalesced Card-0 AG4!
        _lmh_mt8 = (os.environ.get("Q4_LMH_MT8", "0") == "1") and (self.MT == 8)
        self._lmh_groups = {2: [2], 3: [3], 4: [4], 5: [4, 1], 6: [3, 3], 7: [4, 3], 8: ([8] if _lmh_mt8 else [4, 4])}[self.MT]
        self.amax_tiles = [
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32 * gm, 16]), ttnn.uint32, RM, dev, DRAM)
            for gm in self._lmh_groups
        ]
        self.amax_ag_tiles = []
        self._amax_ag_c0 = None
        if self.nd == 4 and self._ag4 is not None:
            ag_t = self._ag4.alloc_small_out_l1(dev, self.M, 16, dtype=ttnn.uint32)
            self.amax_ag_tiles.append(ag_t)
            self._amax_ag_c0 = ttnn.get_device_tensors(ag_t)[0]

        # DevPLE MT persistent buffers (allocated BEFORE trace capture!)
        self._ple_cbuf = None
        self._ple_ch = None
        self._ple_nk_4d = None
        self._ple_nq_4d = None
        self._ple_nc_4d = None
        if self.dev_ple:
            ple0 = mdl.ples[0]
            self._ple_nk_d = ttnn.from_torch(ple0.nk.float().view(1, 1, 1, HC * H), dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
            self._ple_nq_d = ttnn.from_torch(ple0.nq.float().view(1, 1, 1, HC * H), dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
            self._ple_nc_d = ttnn.from_torch(ple0.nc.float().view(1, 1, 1, HC * H), dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
            if self._ple_fast_mt:
                self._ple_nk_4d = ttnn.from_torch(ple0.nk.float().view(1, HC, 1, H), dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
                self._ple_nq_4d = ttnn.from_torch(ple0.nq.float().view(1, HC, 1, H), dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
                self._ple_nc_4d = ttnn.from_torch(ple0.nc.float().view(1, HC, 1, H), dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
            self._ple_c_d = [
                ttnn.from_torch(ple0.conv[:, k].float().view(1, 1, 1, HC * H), dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
                for k in range(4)
            ]
            self._ple_cbuf = ttnn.allocate_tensor_on_device(ttnn.Shape([1, B, 32, HC * H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_ch = ttnn.allocate_tensor_on_device(ttnn.Shape([1, B, 32, HC * H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_eps = float(C_.EPS)
            self._ple_inv_sqrt_h = float(H ** -0.5)
            g = dev.compute_with_storage_grid_size()
            nc_p = min(g.x * g.y, (HC * H) // 32)
            self._ple_crs = ttnn.num_cores_to_corerangeset(nc_p, g, True)
            self._ple_rta = ttnn.RuntimeArgs()
            nt_tot = (HC * H) // 32
            self._ple_nt_s = nt_tot
            base_t, rem_t = divmod(nt_tot, nc_p)
            cur = 0
            for i in range(nc_p):
                cnt = base_t + (1 if i < rem_t else 0)
                c = ttnn.CoreCoord(i % g.x, i // g.x)
                self._ple_rta[c.x][c.y] = [cur, cnt]
                cur += cnt
            self._ple_cbs_fwd = [ttnn.CBDescriptor(
                total_size=6 * 2048, core_ranges=self._ple_crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
            )]
            self._ple_cbs_com = [ttnn.CBDescriptor(
                total_size=3 * 2048, core_ranges=self._ple_crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
            )]
            # R2-3a DevPLE fused conv + gate pre-expanded weights & 80-core (0,0)..(9,7) plans
            self._ple_cw_4d = None
            self._ple_wkq_4d = None
            self._ple_nc_32d = None
            self._ple_conv_plan = None
            self._ple_gate_plan = None
            if self._ple_conv_fuse:
                cw_t = torch.empty(HC, 4, 32, H, dtype=torch.bfloat16)
                for _s in range(HC):
                    _s0, _s1 = _s * H, (_s + 1) * H
                    for _k in range(4):
                        cw_t[_s, _k] = ple0.conv[_s0:_s1, _k].float().to(torch.bfloat16).unsqueeze(0).expand(32, H)
                self._ple_cw_4d = ttnn.from_torch(
                    cw_t.contiguous().view(1, HC * 4, 32, H),
                    dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep,
                )
                self._ple_conv_plan = self._build_ple_conv_fuse_plan()
            if self._ple_gate_fuse:
                _nk_f = ple0.nk.float().view(HC, H)
                _nq_f = ple0.nq.float().view(HC, H)
                _nc_f = ple0.nc.float().view(HC, H)
                _wkq_t = (_nk_f * _nq_f).to(torch.bfloat16).unsqueeze(1).expand(HC, 32, H).contiguous().view(1, HC, 32, H)
                _nc_t = _nc_f.to(torch.bfloat16).unsqueeze(1).expand(HC, 32, H).contiguous().view(1, HC, 32, H)
                self._ple_wkq_4d = ttnn.from_torch(
                    _wkq_t, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep,
                )
                self._ple_nc_32d = ttnn.from_torch(
                    _nc_t, dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep,
                )
                self._ple_gate_plan = self._build_ple_gate_plan()

        self._tid_all = None
        self._tid_l0 = None
        self._tid_rest = None
        self._tid_ple_commit = None
        moe_name = (
            f"ExpertMMV_BF4BF8_MT(MT={self.MT},BU_U={self.emmv_mt.bu_u},SBLK={self.emmv_mt.max_slots_blk},fid={self.emmv_mt.fid},fast={int(self.emmv_mt.fast)},dnoc={int(self.emmv_mt.dual_noc)})"
            if self.use_mt_emmv
            else (f"PfgMoE(LoFi,bf4_bf4)" if self.use_pfg_moe else f"2xExpertMMV_BF4BF8(M=32)")
        )
        rt_name = (
            f"RT17_MT({self.rt17_mt.fid_name})"
            if self.use_rt17_mt
            else (
                ("RouteMT" + ("_LoFi" if self._rt_lofi else "") + ("_1D" if self._rt_mt_1d else ""))
                if self.use_mt_emmv else "Route8V"
            )
        )
        gdn_name = (
            "Turbo"
            + ("+DualNoC" if os.environ.get("Q4_GDN_BT_DUAL_NOC", "0") == "1" else "")
            + ("+Fast" if os.environ.get("Q4_GDN_BT_FAST", "0") == "1" else "")
            + ("+BTLoFi" if os.environ.get("Q4_GDN_BT_LOFI", "0") == "1" else "")
            + ("+LoFi" if self._gdn_mt_lofi else "")
            + ("+1D" if self._gdn_mt_1d else "")
        )
        ple_name = ("DevPLE_FastMT" if self._ple_fast_mt else "DevPLE_MT") + ("+V2" if self._ple_fast_v2 else "") + (f"+Bcast4(b={int(self._ple_u8_borrowed)})" if self._ple_bcast4 else "") + (f"+L0Ovl(cq1={int(self._ple_ovl_cq1)})" if self._ple_ovl else "")
        ccl_name = "HC2MT+RingAG4_FUSED" if self._fuse_hc2mt_ag4 else "RingAG4_MT"
        emb_tag = (
            f" | EmbGatherMT=1(shared={int(getattr(mdl, 'embed_dev', None) is not None)})"
            if self._emb_gather_mt
            else (" | DevEmb=1" if self._verify_dev_emb else "")
        )
        print(f"[LEVER DF2_UNIFIED_MT active] B={B}xR={R} (M={self.M}, MT={self.MT}) | HC=hc2mt | GDN={gdn_name} | QSA=SingleWaveMT | PLE={ple_name} | RT={rt_name} | MoE={moe_name} | CCL={ccl_name}{emb_tag}", flush=True)

    def _get_mm_cfg(self, M: int, K: int, N: int):
        key = (M, K, N)
        pc = self._mm_cfgs.get(key)
        if pc is None:
            import mmcfg
            pc = mmcfg.cfg2d(self.dev, M, K, N)
            self._mm_cfgs[key] = pc
        return pc

    def _get_mm_cfg_1d(self, M: int, K: int, N: int):
        key = (M, K, N)
        pc = self._mm_cfgs_1d.get(key)
        if pc is None:
            import ttnn
            g = self.dev.compute_with_storage_grid_size()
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
            if best_c >= 48 or best_c == nt:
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
            pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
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
            self._mm_cfgs_1d[key] = pc
        return pc

    def sync_dev_ple_cbufs(self, cbuf_list: Sequence[torch.Tensor]):
        import ttnn
        from flash_card import H, HC
        buf = torch.zeros(1, self.B, 32, HC * H, dtype=torch.bfloat16)
        for b, cb in enumerate(cbuf_list):
            buf[0, b, :9, :] = cb.to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(buf, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
            self._ple_cbuf,
        )

    def zero_sparse_rings(self):
        self.sparse_step.reset_ring_history()
        for qs in self.qsa_sparse.values():
            qs.zero_rings()

    def _build_ple_conv_fuse_plan(self):
        import ttnn
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 7))])
        rta = ttnn.RuntimeArgs()
        for y in range(8):
            for x in range(10):
                rta[x][y] = [y * 10 + x]
        cb = lambda i, n: ttnn.CBDescriptor(
            total_size=n * 2048, core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)],
        )
        cbs = [cb(0, 8), cb(1, 16), cb(2, 2), cb(3, 2), cb(4, 16), cb(16, 2)]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False,
        )
        return (crs, rta, cbs, cc, os.path.join(_HERE, "kernels", "ple_conv_fuse_mt_dm.cpp"),
                os.path.join(_HERE, "kernels", "ple_conv_fuse_mt_compute.cpp"))

    def _run_ple_conv_fuse_mt(self, h, gv4, gvn4):
        import ttnn
        from flash_card import H, HC
        crs, rta, cbs, cc, src_dm, src_cmp = self._ple_conv_plan
        h_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG,
        )
        io = [self._ple_cbuf, gvn4, self._ple_ch, self._ple_cw_4d, gv4, h, h_out]
        acc = [v for t in io for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [t.buffer_address() for t in io]
        kd0 = ttnn.KernelDescriptor(
            kernel_source=src_dm, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[0, self.B, self.R, self.MT] + acc,
            runtime_args=rta, common_runtime_args=cra, config=ttnn.ReaderConfigDescriptor(),
        )
        kd1 = ttnn.KernelDescriptor(
            kernel_source=src_dm, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[1, self.B, self.R, self.MT] + acc,
            runtime_args=rta, common_runtime_args=cra, config=ttnn.WriterConfigDescriptor(),
        )
        kdc = ttnn.KernelDescriptor(
            kernel_source=src_cmp, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[self.MT], runtime_args=ttnn.RuntimeArgs(), config=cc,
        )
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd0, kd1, kdc], semaphores=[], cbs=cbs))
        return h_out

    def _build_ple_gate_plan(self):
        import struct
        import ttnn
        from flash_card import H
        dev = self.dev
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 7))])
        cores = [ttnn.CoreCoord(x, y) for y in range(8) for x in range(10)]
        pw = [dev.worker_core_from_logical_core(c) for c in cores]
        wset = {(p.x, p.y) for p in pw}
        g0 = pw[0]
        runs = []
        for x in sorted({p.x for p in pw}):
            if runs and x == runs[-1][1] + 1:
                runs[-1][1] = x
            else:
                runs.append([x, x])
        rects = []
        for xa, xb in runs:
            ys = sorted({y for (x, y) in wset if xa <= x <= xb})
            yruns = []
            for y in ys:
                if yruns and y == yruns[-1][1] + 1:
                    yruns[-1][1] = y
                else:
                    yruns.append([y, y])
            for ya, yb in yruns:
                area = (xb - xa + 1) * (yb - ya + 1)
                has_g0 = (xa <= g0.x <= xb) and (ya <= g0.y <= yb)
                rects.append((xa, ya, xb, yb, area - (1 if has_g0 else 0)))
        cover = {(x, y) for (xa, ya, xb, yb, _) in rects for x in range(xa, xb + 1) for y in range(ya, yb + 1)}
        assert cover == wset and len(rects) <= 3, (rects, len(cover), len(wset))
        rect_cra = [len(rects)]
        for ri in range(3):
            rect_cra.extend(rects[ri] if ri < len(rects) else (0, 0, 0, 0, 0))

        rta_dm, rta_cmp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for y in range(8):
            rl = pw[y * 10]
            for x in range(10):
                c_idx = y * 10 + x
                rta_dm[x][y] = [c_idx, x, y, rl.x, rl.y, g0.x, g0.y]
                rta_cmp[x][y] = [x, y]

        bf, f32, u32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(
            total_size=n * page, core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)],
        )
        cbs = [
            cb(0, 4, bf, 2048), cb(1, 4, bf, 2048), cb(2, 2, bf, 2048), cb(3, 2, bf, 2048), cb(4, 2, bf, 2048),
            cb(5, 1, f32, 4096), cb(6, 2, f32, 4096), cb(7, 4, f32, 4096), cb(8, 4, f32, 4096),
            cb(9, 8, f32, 4096), cb(10, 4, f32, 4096), cb(11, 8, f32, 4096), cb(12, 1, f32, 4096),
            cb(13, 2, bf, 2048), cb(14, 2, bf, 2048), cb(15, 2, bf, 2048),
            cb(16, 2, bf, 2048), cb(17, 2, bf, 2048), cb(18, 1, u32, 1024),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in range(5)]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False,
        )
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[12] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        f32b = lambda v: struct.unpack("<I", struct.pack("<f", float(v)))[0]
        ct_cmp = [self.MT, f32b(1.0 / H), f32b(H ** -0.5), f32b(self._ple_eps)]
        return (crs, rta_dm, rta_cmp, rect_cra, cbs, sems, cc, ct_cmp,
                os.path.join(_HERE, "kernels", "ple_gate_mt_dm.cpp"),
                os.path.join(_HERE, "kernels", "ple_gate_mt_compute.cpp"))

    def _run_ple_gate_mt(self, h, pk, pv):
        import ttnn
        from flash_card import H, HC
        crs, rta_dm, rta_cmp, rect_cra, cbs, sems, cc, ct_cmp, src_dm, src_cmp = self._ple_gate_plan
        out_mc = ttnn.L1_MEMORY_CONFIG if (self._ple_conv_fuse and self.MT <= 4) else ttnn.DRAM_MEMORY_CONFIG
        gv4 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, out_mc)
        gvn4 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, out_mc)
        io = [h, pk, pv, self._ple_wkq_4d, self._ple_nc_32d, gv4, gvn4]
        acc = [v for t in io for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [t.buffer_address() for t in io] + rect_cra
        kd0 = ttnn.KernelDescriptor(
            kernel_source=src_dm, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[0, self.MT] + acc,
            runtime_args=rta_dm, common_runtime_args=cra, config=ttnn.ReaderConfigDescriptor(),
        )
        kd1 = ttnn.KernelDescriptor(
            kernel_source=src_dm, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[1, self.MT] + acc,
            runtime_args=rta_dm, common_runtime_args=cra, config=ttnn.WriterConfigDescriptor(),
        )
        kdc = ttnn.KernelDescriptor(
            kernel_source=src_cmp, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct_cmp, runtime_args=rta_cmp, config=cc,
        )
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd0, kd1, kdc], semaphores=sems, cbs=cbs))
        return gv4, gvn4

    def _run_dev_ple_mt(self, h):
        import ttnn
        from flash_card import H, HC
        DRAM, TILE = ttnn.DRAM_MEMORY_CONFIG, ttnn.TILE_LAYOUT
        M = self.M
        pk = ttnn.matmul(self.ple_emb, self.m.ple_kp, program_config=self._get_mm_cfg(M, H, HC * H), compute_kernel_config=self.ckc, memory_config=DRAM)
        pv = ttnn.matmul(self.ple_emb, self.m.ple_vp, program_config=self._get_mm_cfg(M, H, H), compute_kernel_config=self.ckc, memory_config=DRAM)
        if self._ple_fast_mt:
            if self._ple_gate_fuse:
                gv4, gvn4 = self._run_ple_gate_mt(h, pk, pv)
                del pk, pv
            else:
                # Zero-pad, zero-permute pure TILE [1, HC, M, H] path (eliminates 8x-padded [1, M, HC, H] rms_norm & RM reshapes!)
                pks = [ttnn.slice(pk, [0, 0, 0, s * H], [1, 1, M, (s + 1) * H], memory_config=DRAM) for s in range(HC)]
                pk4 = ttnn.concat(pks, dim=1, memory_config=DRAM)
                del pk, pks
                key = ttnn.multiply(ttnn.rms_norm(pk4, epsilon=self._ple_eps), self._ple_nk_4d)
                del pk4
                q = ttnn.multiply(ttnn.rms_norm(h, epsilon=self._ple_eps), self._ple_nq_4d)
                kq = ttnn.multiply(key, q)
                del key, q
                gate = ttnn.multiply(ttnn.sum(kq, dim=-1, keepdim=True), self._ple_inv_sqrt_h)
                del kq
                gate_s = ttnn.multiply(ttnn.sqrt(ttnn.clamp(ttnn.abs(gate), min=1e-6)), ttnn.sign(gate))
                del gate
                gv4 = ttnn.multiply(ttnn.sigmoid(gate_s), pv)
                del gate_s, pv
                gvn4 = ttnn.multiply(ttnn.rms_norm(gv4, epsilon=self._ple_eps), self._ple_nc_4d)

            if self._ple_conv_fuse:
                h_out = self._run_ple_conv_fuse_mt(h, gv4, gvn4)
                del gv4, gvn4
                return h_out

            gvns = [ttnn.slice(gvn4, [0, s, 0, 0], [1, s + 1, M, H], memory_config=DRAM) for s in range(HC)]
            gvn = ttnn.concat(gvns, dim=3, memory_config=DRAM)
            del gvn4, gvns

            tp0 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, HC * H]), ttnn.bfloat16, TILE, self.dev, DRAM)
            tp1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, HC * H]), ttnn.bfloat16, TILE, self.dev, DRAM)
            tp2 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, HC * H]), ttnn.bfloat16, TILE, self.dev, DRAM)
            io = [self._ple_cbuf, gvn, self._ple_ch, tp0, tp1, tp2]
            acc = [v for t in io for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            br_pack = (self.R << 16) | self.B
            kd = ttnn.KernelDescriptor(
                kernel_source=os.path.join(_HERE, "kernels", "ple_b4_dm.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._ple_crs,
                compile_time_args=[0, self._ple_nt_s, br_pack] + acc,
                runtime_args=self._ple_rta,
                common_runtime_args=[t.buffer_address() for t in io],
                config=ttnn.ReaderConfigDescriptor(),
            )
            ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=self._ple_cbs_fwd))

            cv = ttnn.multiply(tp0, self._ple_c_d[0])
            cv = ttnn.add(cv, ttnn.multiply(tp1, self._ple_c_d[1]))
            cv = ttnn.add(cv, ttnn.multiply(tp2, self._ple_c_d[2]))
            cv = ttnn.add(cv, ttnn.multiply(gvn, self._ple_c_d[3]))
            cv_act = ttnn.silu(cv)
            del gvn, tp0, tp1, tp2, cv
            cvs = [ttnn.slice(cv_act, [0, 0, 0, s * H], [1, 1, M, (s + 1) * H], memory_config=DRAM) for s in range(HC)]
            cv4 = ttnn.concat(cvs, dim=1, memory_config=DRAM)
            del cv_act, cvs
            d4 = ttnn.add(gv4, cv4)
            del gv4, cv4
            h_out = ttnn.add(h, d4)
            del d4
            return h_out

        hy = ttnn.reshape(ttnn.permute(h, (0, 2, 1, 3)), (1, 1, M, HC * H))
        key = ttnn.rms_norm(ttnn.reshape(pk, (1, M, HC, H)), epsilon=self._ple_eps)
        key = ttnn.multiply(ttnn.reshape(key, (1, 1, M, HC * H)), self._ple_nk_d)
        q = ttnn.rms_norm(ttnn.reshape(hy, (1, M, HC, H)), epsilon=self._ple_eps)
        q = ttnn.multiply(ttnn.reshape(q, (1, 1, M, HC * H)), self._ple_nq_d)
        kq = ttnn.multiply(ttnn.reshape(key, (1, M, HC, H)), ttnn.reshape(q, (1, M, HC, H)))
        gate = ttnn.multiply(ttnn.sum(kq, dim=-1, keepdim=True), self._ple_inv_sqrt_h)
        gate_s = ttnn.multiply(ttnn.sqrt(ttnn.clamp(ttnn.abs(gate), min=1e-6)), ttnn.sign(gate))
        gv = ttnn.reshape(ttnn.multiply(ttnn.sigmoid(gate_s), ttnn.reshape(pv, (1, M, 1, H))), (1, 1, M, HC * H))
        gvn = ttnn.multiply(
            ttnn.reshape(ttnn.rms_norm(ttnn.reshape(gv, (1, M, HC, H)), epsilon=self._ple_eps), (1, 1, M, HC * H)),
            self._ple_nc_d,
        )
        del pk, pv, key, q, kq, gate, gate_s

        tp0 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, HC * H]), ttnn.bfloat16, TILE, self.dev, DRAM)
        tp1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, HC * H]), ttnn.bfloat16, TILE, self.dev, DRAM)
        tp2 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, HC * H]), ttnn.bfloat16, TILE, self.dev, DRAM)
        io = [self._ple_cbuf, gvn, self._ple_ch, tp0, tp1, tp2]
        acc = [v for t in io for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        br_pack = (self.R << 16) | self.B
        kd = ttnn.KernelDescriptor(
            kernel_source=os.path.join(_HERE, "kernels", "ple_b4_dm.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._ple_crs,
            compile_time_args=[0, self._ple_nt_s, br_pack] + acc,
            runtime_args=self._ple_rta,
            common_runtime_args=[t.buffer_address() for t in io],
            config=ttnn.ReaderConfigDescriptor(),
        )
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=self._ple_cbs_fwd))

        cv = ttnn.multiply(tp0, self._ple_c_d[0])
        cv = ttnn.add(cv, ttnn.multiply(tp1, self._ple_c_d[1]))
        cv = ttnn.add(cv, ttnn.multiply(tp2, self._ple_c_d[2]))
        cv = ttnn.add(cv, ttnn.multiply(gvn, self._ple_c_d[3]))
        d = ttnn.add(gv, ttnn.silu(cv))
        hy_new = ttnn.add(hy, d)
        h_out = ttnn.permute(ttnn.reshape(hy_new, (1, M, HC, H)), (0, 2, 1, 3))
        del hy, gv, gvn, tp0, tp1, tp2, cv, d, hy_new
        return h_out

    def _run_ple_commit_mt(self):
        import ttnn
        io = [self._ple_ch, self._ple_cbuf, self.gdn_meta.buf_d]
        acc = [v for t in io for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        br_pack = (self.R << 16) | self.B
        kd = ttnn.KernelDescriptor(
            kernel_source=os.path.join(_HERE, "kernels", "ple_b4_dm.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._ple_crs,
            compile_time_args=[1, self._ple_nt_s, br_pack] + acc,
            runtime_args=self._ple_rta,
            common_runtime_args=[t.buffer_address() for t in io],
            defines=[("PLE_COMMIT", "1")],
            config=ttnn.ReaderConfigDescriptor(),
        )
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=self._ple_cbs_com))

    def _run_layer(self, L: int, h, prev_pend=None):
        import ttnn
        import fl_hc, fl_sh_pf
        from flash_card import H, HC
        from flash_long import inject_rows

        DRAM, L1, TILE = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, ttnn.TILE_LAYOUT
        lay = self.m.layers[L]
        hcf_a = fl_hc.get(lay["gra"], self.dev)
        hcf_m = fl_hc.get(lay["grm"], self.dev)
        fuse_ar_val = self.nd if self.nd > 1 else False

        # 1. Pre-mixer HC2_MT (+ fused prev MoE AllGather inject + opt-in HC2MT_TAP_OUT!)
        use_fused_tap = (L in self.tap_map) and self._hc2mt_tap_fuse and (prev_pend is not None)
        if prev_pend is not None:
            hp, ivp, yp = prev_pend
            x, injb, h = hcf_a.call_hc2_mt_inj(
                hp, ivp, yp, write_h=True, compact_inj=True, out_mc=DRAM,
                fuse_ar=fuse_ar_val, ag4=(self._ag4 if self._fuse_hc2mt_ag4 else None),
                tap_out=(self.tap_bufs[self.tap_map[L]] if use_fused_tap else None),
            )
        else:
            x, injb = hcf_a.call_hc2_mt(h, compact_inj=True, out_mc=DRAM)
        if (L in self.tap_map) and (not use_fused_tap):
            if self._tap_hc_mean:
                _hs = ttnn.sum(h, dim=1, keepdim=True)
                _hm = ttnn.multiply(_hs, 1.0 / HC)
                ttnn.copy(_hm, self.tap_bufs[self.tap_map[L]])
                del _hs, _hm
            else:
                ttnn.copy(x, self.tap_bufs[self.tap_map[L]])

        # 2. Mixer (GDN or Sparse QSA) at full M = 64..256 in ONE pass!
        if lay["type"] == "linear_attention":
            ipds = lay["gq"].ipds
            w_in = ipds.w_il
            K_in, N_in = int(w_in.shape[-2]), int(w_in.shape[-1])
            gdn_mm = self._get_mm_cfg_1d if self._gdn_mt_1d else self._get_mm_cfg
            u_4d = ttnn.matmul(
                x, w_in, program_config=gdn_mm(self.M, K_in, N_in),
                compute_kernel_config=self._gdn_ckc, dtype=ttnn.bfloat16, memory_config=DRAM,
            )
            u = ttnn.reshape(u_4d, (1, self.M, N_in))
            o = self.gdn_b4[L].forward_turbo(u, self.gdn_turbo_st[L], self.gdn_meta, out_mc=(L1 if self._gdn_mt_o_l1 else DRAM))
            del u_4d, u
            w_o = lay["mix"].weights.o_proj_weight
            K_o, N_o = int(w_o.shape[-2]), int(w_o.shape[-1])
            o_4d = ttnn.reshape(o, (1, 1, self.M, K_o))
            mo = ttnn.matmul(
                o_4d, w_o, program_config=gdn_mm(self.M, K_o, N_o),
                compute_kernel_config=self._gdn_ckc, dtype=ttnn.bfloat16, memory_config=DRAM,
            )
            del o, o_4d
        else:
            mo = self.qsa_sparse[L](x, in_sharded=False, out_sharded=False)
        del x

        # 3. Mixer RingAG4 MT + Pre-MLP HC2_MT (+ fused mixer inject!)
        need_mat_h = (L + 1 == self.ple_layer)
        if self.nd > 1:
            if self._fuse_hc2mt_ag4:
                xm, injm, h = hcf_m.call_hc2_mt_inj(
                    h, injb, mo, write_h=True, compact_inj=(not need_mat_h), out_mc=DRAM,
                    fuse_ar=fuse_ar_val, ag4=self._ag4,
                )
                del mo
            else:
                mo_ag = self._ag4(mo) if self._ag4 is not None else self.mc.all_gather_l1(mo)
                del mo
                xm, injm, h = hcf_m.call_hc2_mt_inj(h, injb, mo_ag, write_h=True, compact_inj=(not need_mat_h), out_mc=DRAM, fuse_ar=fuse_ar_val)
                del mo_ag
        else:
            xm, injm, h = hcf_m.call_hc2_mt_inj(h, injb, mo, write_h=True, compact_inj=(not need_mat_h), out_mc=DRAM)
            del mo
        del injb

        # 4. MoE + Shared at full M = 64..256!
        if self.use_mt_emmv:
            pool = self.m.pools[L]
            if self.use_rt17_mt:
                self.rt17_mt(xm, self.rt17_w[L], self._rt_ids_mt, self._rt_wts_mt)
            else:
                rt_mm = self._get_mm_cfg_1d if self._rt_mt_1d else self._get_mm_cfg
                lg = ttnn.matmul(
                    xm, lay["router"],
                    program_config=rt_mm(self.M, H, C_.E),
                    compute_kernel_config=self._rt_ckc,
                    dtype=ttnn.float32,
                    memory_config=DRAM,
                )
                self.route_mt(lg, self._rt_ids_mt, self._rt_wts_mt)
                del lg
            _use_shf = (getattr(lay["shared"], "_shf_run", None) is not None and self.M <= 128)
            sh_t = lay["shared"](xm) if _use_shf else None
            xm_in = ttnn.typecast(xm, ttnn.bfloat8_b, memory_config=DRAM) if os.environ.get("Q4_EMMV_BF_ABF8", "0") == "1" else xm
            if _use_shf:
                y_out = self.emmv_mt(xm_in, pool.w_gu, pool.w_dn, self._rt_ids_mt, self._rt_wts_mt, sh=sh_t, out=self._moe_out_mt)
                del sh_t
                if xm_in is not xm:
                    del xm_in
                del xm
            else:
                moe_out = self.emmv_mt(xm_in, pool.w_gu, pool.w_dn, self._rt_ids_mt, self._rt_wts_mt, out=self._moe_out_mt)
                if xm_in is not xm:
                    del xm_in
                y_out = fl_sh_pf.sh_forward(lay["shared"], xm, ex=moe_out)
                del xm
        elif self.use_pfg_moe:
            # M = 96, 128, 256: 1x trace-safe PfgMoE (LoFi native bf4_bf4, ZERO extra VRAM!) + fused shared!
            if getattr(self.pfg_moe, "shfuse", False):
                y_out = self.pfg_moe(L, xm, self.M, self.M, overlap=lambda: fl_sh_pf.sh_pre_gate(lay["shared"], xm))
                del xm
            else:
                moe_out = self.pfg_moe(L, xm, self.M, self.M)
                y_out = fl_sh_pf.sh_forward(lay["shared"], xm, ex=moe_out)
                del moe_out, xm
        else:
            # M = 64 (MT = 2): 2x emmv_bf(M=32) + TPShared (4.6 ms/48L faster than PfgMoE at M=64!)
            pool = self.m.pools[L]
            y_parts = []
            for mt in range(self.MT):
                xs = ttnn.slice(xm, [0, 0, mt * 32, 0], [1, 1, (mt + 1) * 32, H], memory_config=L1)
                lg = ttnn.matmul(xs, lay["router"], program_config=self._rt_cfg, compute_kernel_config=self.ckc, dtype=ttnn.float32, memory_config=L1)
                ids_l1, wts_l1 = self.rt8v.alloc_outputs()
                self.rt8v(lg, ids_l1, wts_l1)
                sh_t = lay["shared"](xs)
                y_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, H]), ttnn.bfloat16, TILE, self.dev, L1)
                xm_in = ttnn.typecast(xs, ttnn.bfloat8_b, memory_config=L1) if os.environ.get("Q4_EMMV_BF_ABF8", "0") == "1" else xs
                self.emmv_bf(xm_in, pool.w_gu, pool.w_dn, ids_l1, wts_l1, m_rows=32, sh=sh_t, out=y_l1)
                y_parts.append(ttnn.to_memory_config(y_l1, DRAM))
                del xs, lg, ids_l1, wts_l1, sh_t, y_l1
                if xm_in is not None:
                    del xm_in
            del xm
            y_out = ttnn.concat(y_parts, dim=2, memory_config=DRAM)
            del y_parts

        # 5. MoE RingAG4 MT (defer inject into next layer's HC2_MT unless PLE boundary!)
        if self.nd > 1:
            if self._fuse_hc2mt_ag4 and not need_mat_h:
                return None, (h, injm, y_out)
            ym_ag = self._ag4(y_out) if self._ag4 is not None else self.mc.all_gather_l1(y_out)
            del y_out
            if need_mat_h:
                ym = ttnn.sum(ym_ag, dim=1, keepdim=True)
                h_out = inject_rows(h, injm, ym)
                del ym_ag, ym, injm
                return h_out, None
            return None, (h, injm, ym_ag)
        if need_mat_h:
            h_out = inject_rows(h, injm, y_out)
            del y_out, injm
            return h_out, None
        return None, (h, injm, y_out)

    def _run_final_head(self, h, pend=None):
        import ttnn
        import fl_hc
        from flash_card import H
        hcf_f = fl_hc.get(self.m.final, self.dev)
        fuse_ar_val = self.nd if self.nd > 1 else False
        fx_bf8 = (self.MT == 8) if self._final_fx_opt else None
        fx_mc = (
            ttnn.L1_MEMORY_CONFIG
            if (self._final_fx_opt and os.environ.get("Q4_FINAL_FX_L1", "0") == "1" and self.MT <= 4 and len(self._lmh_groups) == 1)
            else ttnn.DRAM_MEMORY_CONFIG
        )
        if pend is not None:
            hp, ivp, yp = pend
            fx, _ = hcf_f.call_hc2_mt_inj(
                hp, ivp, yp, write_h=False, compact_inj=True, out_mc=fx_mc,
                fuse_ar=fuse_ar_val, ag4=(self._ag4 if self._fuse_hc2mt_ag4 else None),
                out_bf8=fx_bf8,
            )
        else:
            fx, _ = hcf_f.call_hc2_mt(h, compact_inj=True, out_mc=fx_mc, out_bf8=fx_bf8)
        v_loc = min(C_.VOCAB, self.lmh.V)
        if len(self._lmh_groups) == 1:
            gm = self._lmh_groups[0]
            self.lmh(fx, amax=self.amax_tiles[0], valid=v_loc, rows=32 * gm, noout=True, af=88, mt=gm)
        else:
            r0 = 0
            for gi, gm in enumerate(self._lmh_groups):
                r1 = r0 + 32 * gm
                fx_s = ttnn.slice(fx, [0, 0, r0, 0], [1, 1, r1, H], memory_config=ttnn.DRAM_MEMORY_CONFIG)
                self.lmh(fx_s, amax=self.amax_tiles[gi], valid=v_loc, rows=32 * gm, noout=True, af=88, mt=gm)
                del fx_s
                r0 = r1
        if self.amax_ag_tiles:
            am_all = self.amax_tiles[0] if len(self.amax_tiles) == 1 else ttnn.concat(self.amax_tiles, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self._ag4.ag_small_rm(am_all, self.amax_ag_tiles[0])
            if len(self.amax_tiles) > 1:
                del am_all
        del fx

    def _build_emb_gather_plan(self):
        import ttnn
        from flash_card import H, HC
        dev = self.dev
        ht = H // 32
        ht_blk = 4
        assert ht % ht_blk == 0, f"H//32={ht} must be divisible by HT_BLK={ht_blk}"
        g = dev.compute_with_storage_grid_size()
        gx, gy = g.x, g.y
        nc = gx * gy
        cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(nc)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        crs_la = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx // 2 - 1, gy - 1))])
        crs_lb = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(gx // 2, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        ra, rb, rf = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rf[c.x][c.y] = [i]
            if c.x < gx // 2:
                ra[c.x][c.y] = [i]
            else:
                rb[c.x][c.y] = [i]
        dm_r0_n0 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
        dm_r0_n1 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1)
        dm_r1_n1 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)
        dm_r1_n0 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
        ids_bytes = self.MT * 128
        cbs = [
            ttnn.CBDescriptor(
                total_size=2 * ht_blk * 2048, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
            ),
            ttnn.CBDescriptor(
                total_size=ids_bytes, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=ids_bytes)],
            ),
            ttnn.CBDescriptor(
                total_size=2 * ht_blk * 2048, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=2048)],
            ),
        ]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, math_approx_mode=False,
        )
        acc = [v for t in (self._emb_dev, self._tok_ids_d, self.h_in) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct0 = [0, ht, ht_blk, HC, nc] + acc
        ct1 = [1, ht, ht_blk, HC, nc] + acc
        ct_c = [ht, ht_blk, nc]
        dm_src = os.path.join(_HERE, "kernels", "emb_gather_mt_dm.cpp")
        cp_src = os.path.join(_HERE, "kernels", "emb_gather_mt_compute.cpp")
        return (crs, crs_la, crs_lb, ra, rb, rf, dm_r0_n0, dm_r0_n1, dm_r1_n1, dm_r1_n0, cbs, cc, ct0, ct1, ct_c, dm_src, cp_src)

    def _run_emb_gather_mt(self):
        import ttnn
        crs, crs_la, crs_lb, ra, rb, rf, dm_r0_n0, dm_r0_n1, dm_r1_n1, dm_r1_n0, cbs, cc, ct0, ct1, ct_c, dm_src, cp_src = self._emb_plan
        crta = [self._emb_dev.buffer_address(), self._tok_ids_d.buffer_address(), self.h_in.buffer_address(), self.MT]
        mk = lambda c_, ct_, r_, cfg_: ttnn.KernelDescriptor(
            kernel_source=dm_src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=c_, compile_time_args=ct_, runtime_args=r_, common_runtime_args=crta, config=cfg_,
        )
        cp = ttnn.KernelDescriptor(
            kernel_source=cp_src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct_c, runtime_args=rf, common_runtime_args=[self.MT], config=cc,
        )
        pd = ttnn.ProgramDescriptor(
            kernels=[mk(crs_la, ct0, ra, dm_r0_n0), mk(crs_lb, ct0, rb, dm_r0_n1),
                     mk(crs_la, ct1, ra, dm_r1_n1), mk(crs_lb, ct1, rb, dm_r1_n0), cp],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op([self._emb_dev, self._tok_ids_d, self.h_in], pd)

    def _build_ple_u8_tilize_plan(self):
        import ttnn
        from flash_card import H
        dev = self.dev
        nt = H // 32
        ht_blk = 4
        assert nt % ht_blk == 0, f"H//32={nt} must be divisible by HT_BLK={ht_blk}"
        g = dev.compute_with_storage_grid_size()
        gx, gy = g.x, g.y
        nc = gx * gy
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        rta = ttnn.RuntimeArgs()
        for i in range(nc):
            c = ttnn.CoreCoord(i % gx, i // gx)
            rta[c.x][c.y] = [i]
        raw_strip_bytes = 32 * (ht_blk * 32)  # 4096 B
        cbs = [
            ttnn.CBDescriptor(
                total_size=2 * ht_blk * 2048, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
            ),
            ttnn.CBDescriptor(
                total_size=512, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=512)],
            ),
            ttnn.CBDescriptor(
                total_size=raw_strip_bytes, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=raw_strip_bytes)],
            ),
            ttnn.CBDescriptor(
                total_size=2 * ht_blk * 2048, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=2048)],
            ),
        ]
        ct_r = (
            [nt, ht_blk, nc]
            + ttnn.TensorAccessorArgs(self._ple_u8_rm).get_compile_time_args()
            + ttnn.TensorAccessorArgs(self._ple_lut_d).get_compile_time_args()
        )
        ct_c = [nt, ht_blk, nc]
        ct_w = [nt, ht_blk, nc] + ttnn.TensorAccessorArgs(self.ple_emb).get_compile_time_args()
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=False, dst_full_sync_en=False,
        )
        src_r = os.path.join(_HERE, "kernels", "ple_u8_tilize_mt_reader.cpp")
        src_c = os.path.join(_HERE, "kernels", "ple_u8_tilize_mt_compute.cpp")
        src_w = os.path.join(_HERE, "kernels", "ple_u8_tilize_mt_writer.cpp")
        return (crs, rta, cbs, ct_r, ct_c, ct_w, cc, src_r, src_c, src_w)

    def _run_ple_u8_tilize_mt(self):
        import ttnn
        crs, rta, cbs, ct_r, ct_c, ct_w, cc, src_r, src_c, src_w = self._ple_u8_plan
        lut_addr = self._ple_lut_d.buffer_address()
        out_addr = self.ple_emb.buffer_address()
        if self.nd == 4 and self._ple_u8_rm_c0 is not None and self._ple_u8_rm_c0 is not self._ple_u8_rm:
            c0_raw_addr = self._ple_u8_rm_c0.buffer_address()
            rem_raw_addr = self._ple_u8_rm.buffer_address()
            mesh_pd = ttnn.MeshProgramDescriptor()
            for r in range(4):
                raw_addr = c0_raw_addr if r == 0 else rem_raw_addr
                kd_r = ttnn.KernelDescriptor(
                    kernel_source=src_r, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs, compile_time_args=ct_r, runtime_args=rta,
                    common_runtime_args=[raw_addr, lut_addr, self.MT],
                    config=ttnn.ReaderConfigDescriptor(),
                )
                kd_c = ttnn.KernelDescriptor(
                    kernel_source=src_c, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs, compile_time_args=ct_c, runtime_args=rta,
                    common_runtime_args=[self.MT], config=cc,
                )
                kd_w = ttnn.KernelDescriptor(
                    kernel_source=src_w, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs, compile_time_args=ct_w, runtime_args=rta,
                    common_runtime_args=[out_addr, self.MT],
                    config=ttnn.WriterConfigDescriptor(),
                )
                mc_r = ttnn.MeshCoordinate(0, r)
                mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = ttnn.ProgramDescriptor(
                    kernels=[kd_r, kd_c, kd_w], semaphores=[], cbs=cbs
                )
            ttnn.generic_op([self._ple_u8_rm, self._ple_lut_d, self.ple_emb], mesh_pd)
        else:
            kd_r = ttnn.KernelDescriptor(
                kernel_source=src_r, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=ct_r, runtime_args=rta,
                common_runtime_args=[self._ple_u8_rm.buffer_address(), lut_addr, self.MT],
                config=ttnn.ReaderConfigDescriptor(),
            )
            kd_c = ttnn.KernelDescriptor(
                kernel_source=src_c, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=ct_c, runtime_args=rta,
                common_runtime_args=[self.MT], config=cc,
            )
            kd_w = ttnn.KernelDescriptor(
                kernel_source=src_w, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=ct_w, runtime_args=rta,
                common_runtime_args=[out_addr, self.MT],
                config=ttnn.WriterConfigDescriptor(),
            )
            pd = ttnn.ProgramDescriptor(kernels=[kd_r, kd_c, kd_w], semaphores=[], cbs=cbs)
            ttnn.generic_op([self._ple_u8_rm, self._ple_lut_d, self.ple_emb], pd)

    def _upload_tok_ids(self, flat_toks):
        import ttnn
        self._tok_ids_h_np[:] = flat_toks
        ht = (
            self._tok_ids_mt
            if self._tok_ids_borrowed
            else ttnn.from_torch(self._tok_ids_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep)
        )
        ttnn.copy_host_to_device_tensor(ht, self._tok_ids_d)

    def _gather_and_upload_ple(self, tokens_b, cq_id=0):
        import ttnn
        from flash_card import H
        for b in range(self.B):
            self._ple_hist_lens[b] = len(self.ples[b].hist)
        if self._ple_bcast4:
            self.ples[0].embed_batch_all_u8(self.ples, tokens_b, self._ple_u8_host_np)
            ht = (
                self._ple_u8_host_c0
                if self._ple_u8_borrowed
                else ttnn.from_torch(
                    self._ple_u8_host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=self._ple_u8_c0_mapper,
                )
            )
            ttnn.copy_host_to_device_tensor(ht, self._ple_u8_rm_c0, cq_id=cq_id)
        else:
            if self._ple_batch_mt:
                self.ples[0].embed_batch_all_u16(self.ples, tokens_b, self._ple_all_u16_np)
                pe = self._ple_all_u16.view(1, 1, self.M, H).contiguous()
            else:
                for b in range(self.B):
                    self.ples[b].embed_batch_into_u16([int(t) for t in tokens_b[b]], self._ple_u16_np[b])
                pe = torch.cat(self._ple_u16, dim=0).view(1, 1, self.M, H).contiguous()
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pe, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                self.ple_emb,
                cq_id=cq_id,
            )

    def _run_prep_h_in(self):
        import ttnn
        from flash_card import H, HC
        if self._emb_gather_mt and self._emb_dev is not None and self._tok_ids_d is not None:
            if self._coalesce_h2d:
                self.sparse_step.run_meta_unpack()
            self._run_emb_gather_mt()
            return self.h_in, None
        if self._verify_dev_emb and self._emb_dev is not None and self._tok_ids_d is not None:
            if self._coalesce_h2d:
                self.sparse_step.run_meta_unpack()
            e_emb = ttnn.embedding(
                self._tok_ids_d, self._emb_dev,
                layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            e1 = ttnn.reshape(e_emb, (1, 1, self.M, H))
            h = ttnn.concat([e1] * HC, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            del e_emb, e1
            return h, None
        if self._coalesce_h2d and self._ep_in is not None:
            self.sparse_step.run_meta_unpack()
            ep_src = ttnn.tilize(self._ep_in, memory_config=ttnn.DRAM_MEMORY_CONFIG) if self._ep_h2d_rm else self._ep_in
            e1 = ttnn.slice(ep_src, [0, 0, 0, 0], [1, 1, self.M, H], memory_config=ttnn.DRAM_MEMORY_CONFIG)
            h = ttnn.concat([e1] * HC, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            del e1
            if self._ep_has_ple:
                pe1 = ttnn.slice(ep_src, [0, 1, 0, 0], [1, 2, self.M, H], memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.copy(pe1, self.ple_emb)
                del pe1
            if self._ep_h2d_rm:
                del ep_src
            return h, None
        if self._coalesce_h2d:
            self.sparse_step.run_meta_unpack()
        return self.h_in, None

    def _run_seg_l0(self):
        import ttnn
        h, pend = self._run_prep_h_in()
        for L in range(self.ple_layer):
            h, pend = self._run_layer(L, h, prev_pend=pend)
        assert pend is None, "Q4_DF2_PLE_OVL requires need_mat_h=True at L=ple_layer-1"
        ttnn.copy(h, self._h_l0)
        del h

    def _run_seg_rest(self):
        if self._ple_bcast4:
            if self.nd == 4 and self._ag4 is not None:
                self._ag4.bcast4_rm(self._ple_u8_rm, src_c0=self._ple_u8_rm_c0)
            self._run_ple_u8_tilize_mt()
        h = self._run_dev_ple_mt(self._h_l0)
        pend = None
        for L in range(self.ple_layer, C_.NL):
            h, pend = self._run_layer(L, h, prev_pend=pend)
        self._run_final_head(h, pend=pend)

    def _run_unified(self):
        h, pend = self._run_prep_h_in()
        for L in range(self.ple_layer):
            h, pend = self._run_layer(L, h, prev_pend=pend)
        if self.dev_ple:
            if self._ple_bcast4:
                if self.nd == 4 and self._ag4 is not None:
                    self._ag4.bcast4_rm(self._ple_u8_rm, src_c0=self._ple_u8_rm_c0)
                self._run_ple_u8_tilize_mt()
            h = self._run_dev_ple_mt(h)
        for L in range(self.ple_layer, C_.NL):
            h, pend = self._run_layer(L, h, prev_pend=pend)
        self._run_final_head(h, pend=pend)

    def prepare_batch_step(self, session_ids: Sequence[int], from_high: bool = False):
        assert len(session_ids) == self.B
        pts, p0s = self.sparse_mgr.reserve_step(session_ids, R=self.R, from_high=from_high)
        self.sparse_step.prepare(pts, p0s, pt_version=getattr(self.sparse_mgr, 'pt_version', None))
        return pts, p0s

    def step_batch(self, tokens_b: Sequence[Sequence[int]], session_ids: Sequence[int], trace: bool = True) -> List[List[int]]:
        import ttnn
        from flash_card import H, HC
        assert len(tokens_b) == self.B and all(len(t) == self.R for t in tokens_b)
        self.prepare_batch_step(session_ids)

        flat_toks = [int(t) for row in tokens_b for t in row]
        if self._ple_ovl:
            # 1. Upload ONLY token IDs (or embeddings) on CQ0
            if (self._emb_gather_mt or self._verify_dev_emb) and self._tok_ids_d is not None:
                self._upload_tok_ids(flat_toks)
            elif self._coalesce_h2d and self._ep_in is not None:
                if self._ep_h2d_rm and self._ep_host is not None:
                    self._ep_host[0, 0].copy_(self.m.embed[flat_toks])
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(self._ep_host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep),
                        self._ep_in,
                    )
                else:
                    e1 = self.m.embed[flat_toks].view(1, 1, self.M, H).to(torch.bfloat16).contiguous()
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(e1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                        self._ep_in,
                    )
            else:
                e = self.m.embed[flat_toks].view(1, 1, self.M, H).expand(1, HC, self.M, H).contiguous().to(torch.bfloat16)
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(e, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                    self.h_in,
                )

            # 2. Launch Segment 0 (meta_unpack + emb_gather_mt + Layer 0 -> _h_l0) async on CQ0!
            if trace and self._tid_l0 is not None:
                ttnn.execute_trace(self.dev, self._tid_l0, cq_id=0, blocking=False)
            else:
                self._run_seg_l0()

            # 3. Overlap CPU HostPLE u8 gather + Card-0 u8 H2D on CQ1 while Layer 0 runs on Blackhole!
            if self._ple_ovl_cq1:
                self._gather_and_upload_ple(tokens_b, cq_id=1)
                ev_ple = ttnn.record_event(self.dev, 1)
                ttnn.wait_for_event(0, ev_ple)
            else:
                self._gather_and_upload_ple(tokens_b, cq_id=0)

            # 4. Run Segment 1 (bcast4_rm + ple_u8_tilize_mt + DevPLE(_h_l0) + Layers 1..47 + FinalHead)
            if trace and self._tid_rest is not None:
                ttnn.execute_trace(self.dev, self._tid_rest, cq_id=0, blocking=True)
            else:
                self._run_seg_rest()
                ttnn.synchronize_device(self.dev)
        else:
            if (self._emb_gather_mt or self._verify_dev_emb) and self._tok_ids_d is not None:
                self._upload_tok_ids(flat_toks)
                if self.ple_layer > 0:
                    self._gather_and_upload_ple(tokens_b, cq_id=0)
            elif self._coalesce_h2d and self._ep_in is not None:
                if self._ep_h2d_rm and self._ep_host is not None:
                    self._ep_host[0, 0].copy_(self.m.embed[flat_toks])
                    if self._ep_has_ple:
                        if self._ple_batch_mt:
                            for b in range(self.B):
                                self._ple_hist_lens[b] = len(self.ples[b].hist)
                            self.ples[0].embed_batch_all_u16(self.ples, tokens_b, self._ep_host[0, 1].view(torch.uint16).numpy())
                        else:
                            for b in range(self.B):
                                self._ple_hist_lens[b] = len(self.ples[b].hist)
                                self.ples[b].embed_batch_into_u16([int(t) for t in tokens_b[b]], self._ple_u16_np[b])
                            self._ep_host[0, 1].copy_(torch.cat(self._ple_u16, dim=0))
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(self._ep_host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep),
                        self._ep_in,
                    )
                    if self.ple_layer > 0 and not self._ep_has_ple:
                        self._gather_and_upload_ple(tokens_b, cq_id=0)
                else:
                    e1 = self.m.embed[flat_toks].view(1, 1, self.M, H).to(torch.bfloat16)
                    if self._ep_has_ple:
                        if self._ple_batch_mt:
                            for b in range(self.B):
                                self._ple_hist_lens[b] = len(self.ples[b].hist)
                            self.ples[0].embed_batch_all_u16(self.ples, tokens_b, self._ple_all_u16_np)
                            pe = self._ple_all_u16.view(1, 1, self.M, H)
                        else:
                            for b in range(self.B):
                                self._ple_hist_lens[b] = len(self.ples[b].hist)
                                self.ples[b].embed_batch_into_u16([int(t) for t in tokens_b[b]], self._ple_u16_np[b])
                            pe = torch.cat(self._ple_u16, dim=0).view(1, 1, self.M, H)
                        ep = torch.cat([e1, pe], dim=1).contiguous()
                    else:
                        ep = e1.contiguous()
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(ep, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                        self._ep_in,
                    )
                    if self.ple_layer > 0 and not self._ep_has_ple:
                        self._gather_and_upload_ple(tokens_b, cq_id=0)
            else:
                e = self.m.embed[flat_toks].view(1, 1, self.M, H).expand(1, HC, self.M, H).contiguous().to(torch.bfloat16)
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(e, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                    self.h_in,
                )
                if self.ple_layer > 0:
                    self._gather_and_upload_ple(tokens_b, cq_id=0)

            if trace and self._tid_all is not None:
                ttnn.execute_trace(self.dev, self._tid_all, cq_id=0, blocking=True)
            else:
                self._run_unified()
                ttnn.synchronize_device(self.dev)

        if self._amax_ag_c0 is not None:
            a = ttnn.to_torch(self._amax_ag_c0).view(torch.int32).numpy().view(np.uint32).reshape(self.nd, self.B, self.R, 16)
            best_c = np.argmax(a[:, :, :, 0], axis=0)
            bi = np.arange(self.B)[:, None]
            ri = np.arange(self.R)[None, :]
            return (a[best_c, bi, ri, 1].astype(np.int64) + best_c * self.lmh.V).tolist()
        out_all = []
        for gi, gm in enumerate(self._lmh_groups):
            bg = gm * (32 // self.R)
            am_dts = ttnn.get_device_tensors(self.amax_tiles[gi])
            a0 = ttnn.to_torch(am_dts[0]).view(torch.int32).numpy().view(np.uint32).reshape(bg, self.R, 16)
            best_k = a0[:, :, 0].copy()
            best_id = a0[:, :, 1].astype(np.int64)
            for c_ in range(1, len(am_dts)):
                ac = ttnn.to_torch(am_dts[c_]).view(torch.int32).numpy().view(np.uint32).reshape(bg, self.R, 16)
                better = ac[:, :, 0] > best_k
                best_k = np.where(better, ac[:, :, 0], best_k)
                best_id = np.where(better, ac[:, :, 1].astype(np.int64) + c_ * self.lmh.V, best_id)
            out_all.extend(best_id.tolist())
        return out_all

    def commit_batch_step(self, session_ids: Sequence[int], keeps: Sequence[int], tokens_b: Sequence[Sequence[int]], trace: bool = True):
        import ttnn
        assert len(session_ids) == self.B and len(keeps) == self.B
        self.sparse_mgr.commit_step(session_ids, [int(k) for k in keeps])
        self.sparse_step.record_commit([int(k) for k in keeps])
        self.gdn_meta.set_keeps_and_flip([int(k) for k in keeps], flip=True)
        if self.ple_layer > 0:
            for b, keep in enumerate(keeps):
                del self.ples[b].hist[self._ple_hist_lens[b] + int(keep):]
            if self.dev_ple:
                # Reuses self.gdn_meta.buf_d (already uploaded above!); blocking=True prevents async H2D race!
                if trace and self._tid_ple_commit is not None:
                    ttnn.execute_trace(self.dev, self._tid_ple_commit, cq_id=0, blocking=(not self._async_commit))
                else:
                    self._run_ple_commit_mt()
                    ttnn.synchronize_device(self.dev)

    def warmup_and_capture(self, sample_tok: int = 0):
        import ttnn
        from flash_card import H, HC
        if (self._emb_gather_mt or self._verify_dev_emb) and self._tok_ids_d is not None:
            self._upload_tok_ids([int(sample_tok)] * self.M)
        else:
            e = self.m.embed[[int(sample_tok)] * self.M].view(1, 1, self.M, H).expand(1, HC, self.M, H).contiguous().to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(e, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                self.h_in,
            )
        if self._ple_bcast4 and self._ple_u8_rm_c0 is not None:
            self._ple_u8_host.zero_()
            ht = (
                self._ple_u8_host_c0
                if self._ple_u8_borrowed
                else ttnn.from_torch(
                    self._ple_u8_host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=self._ple_u8_c0_mapper,
                )
            )
            ttnn.copy_host_to_device_tensor(ht, self._ple_u8_rm_c0, cq_id=0)
        # Dummy valid page tables & positions for warmup (page 0, pos 0)
        self.gdn_meta.reset()
        self.sparse_step.prepare([[0] for _ in range(self.B)], [0] * self.B)
        if self._ple_ovl:
            self._run_seg_l0()
            self._run_seg_rest()
            ttnn.synchronize_device(self.dev)
            self._tid_l0 = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_seg_l0()
            ttnn.end_trace_capture(self.dev, self._tid_l0, cq_id=0)
            ttnn.synchronize_device(self.dev)
            self._tid_rest = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_seg_rest()
            ttnn.end_trace_capture(self.dev, self._tid_rest, cq_id=0)
            ttnn.synchronize_device(self.dev)
        else:
            self._run_unified()
            ttnn.synchronize_device(self.dev)
            self._tid_all = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_unified()
            ttnn.end_trace_capture(self.dev, self._tid_all, cq_id=0)
            ttnn.synchronize_device(self.dev)
        if self.dev_ple:
            self.gdn_meta.reset()
            self._run_ple_commit_mt()
            ttnn.synchronize_device(self.dev)
            self._tid_ple_commit = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_ple_commit_mt()
            ttnn.end_trace_capture(self.dev, self._tid_ple_commit, cq_id=0)
            ttnn.synchronize_device(self.dev)

    def close(self):
        import ttnn
        for tid in (self._tid_all, self._tid_l0, self._tid_rest, self._tid_ple_commit):
            if tid is not None:
                try:
                    ttnn.release_trace(self.dev, tid)
                except Exception:
                    pass
        self._tid_all = self._tid_l0 = self._tid_rest = self._tid_ple_commit = None
        for qs in self.qsa_sparse.values():
            qs.close()
        self.sparse_step.close()
        if self.emmv_mt is not None:
            self.emmv_mt.close()
        self._emb_dev = None
        _c0_own = self._ple_u8_rm_c0 if (self._ple_u8_rm_c0 is not None and self._ple_u8_rm_c0 is not self._ple_u8_rm) else None
        self._ple_u8_rm_c0 = None
        to_free = [
            self.h_in, self._h_l0, self._ep_in, self.ple_emb, self._ple_u8_rm, _c0_own, self._ple_lut_d,
            self._ple_cbuf, self._ple_ch,
            self._ple_nk_4d, self._ple_nq_4d, self._ple_nc_4d,
            self._tok_ids_d,
            getattr(self.gdn_meta, "buf_d", None),
            self._rt_ids_mt, self._rt_wts_mt, self._moe_out_mt,
        ]
        if self.rt17_w:
            to_free.extend(self.rt17_w.values())
            self.rt17_w = None
        to_free.extend(self.tap_bufs)
        to_free.extend(self.amax_tiles)
        to_free.extend(self.amax_ag_tiles)
        for st in self.gdn_turbo_st.values():
            for attr in ("base_rec", "conv_hist0", "conv_hist1", "delta_cache0", "delta_cache1"):
                to_free.append(getattr(st, attr, None))
        for t in to_free:
            if t is not None:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
