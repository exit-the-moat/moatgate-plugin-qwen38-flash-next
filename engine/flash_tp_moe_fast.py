# PFL_MOE_FAST: Fast 1-card MoE prefill engine for Qwen4-35B-A3B on bsfp4 weights (BsPool).
# Replaces BlockMoE's 13-round sparse_matmul + ~35 gather/combine ops with 6 device ops per layer:
#   1. x_rm = to_layout(xm, ROW_MAJOR)
#   2. moepack: fused 110-core token-row gather + hardware tilize -> xs [1, nslot, 32, H] TILE
#   3. PfgMM gate_up: on-card self-scheduled (PFG_SELF) bsfp4 4-tile decode (PFG_DEC4) + paired FPU + in-DEST SwiGLU (PFG_INSILU)
#   4. PfgMM down: on-card self-scheduled bsfp4 4-tile decode + matmul -> y_tile [1, nslot, 32, H] TILE
#   5. y_rm = to_layout(y_tile, ROW_MAJOR)
#   6. moecomb: fused 110-core K=8 weighted gather-combine in fp32 DEST (ELWMUL+COL acc_to_dest=1) -> out [1, 1, C, H] TILE
# Opt-in via PFL_MOE_FAST=1 (default OFF). Shares the exact same 18.14 GB bsfp4 BsPool as decode (0 extra weight DRAM).
import os
import sys
import time
import numpy as np
import torch
import ttnn

from flash_card import E, H, I, K, ckc
from flash_tp import ND
import mmcfg

_HERE = os.path.dirname(os.path.abspath(__file__))
_KDIR = os.path.join(_HERE, "bsfp4", "prefill")
_WRAP = os.path.join(_HERE, "bsfp4", "wrapper")
if _WRAP not in sys.path:
    sys.path.insert(0, _WRAP)

ENABLED = os.environ.get("PFL_MOE_FAST", "0") == "1"
DEVTOPK = os.environ.get("FLASH_DEVTOPK", "1") == "1"
OVERLAP_ON = os.environ.get("PFL_OVERLAP", "1") == "1"
_CACHE_BASE = os.environ.get("MOATGATE_CACHE_DIR") or os.environ.get("FLASH_CACHE_DIR") or os.environ.get("FLASH_TTCACHE") or "/out"
CONV = os.environ.get("FLASH_BS_CONV") or f"{_CACHE_BASE}/conv"
HT = H // 32


def _make_gtable(mesh, layer, which):
    import ink_bsfp4 as B
    Kd = H if which == "gu" else I
    KT = Kd // 32
    _, goff, _ = B.s_layout(KT)
    scales = np.load(f"{CONV}/L{layer}.{which}.scales.npy", mmap_mode="r")
    gwords = scales[:, 0, goff:goff + 4].copy().view(np.uint32).reshape(E)
    hi = ((gwords & 0xFFFF).astype(np.uint32) << 16).view(np.float32)
    lo = (((gwords >> 16) & 0xFFFF).astype(np.uint32) << 16).view(np.float32)
    g = torch.from_numpy((hi + lo).astype(np.float32))
    return ttnn.from_torch(
        g.reshape(E, 1).repeat(1, 64).contiguous(),
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


class PfgMoE:
    """Fast 1-card prefill routed-expert engine on bsfp4 BsPool (PFL_MOE_FAST=1)."""

    def __init__(self, model):
        pool0 = next((p for p in getattr(model, "pools", ()) if p is not None), None)
        self.tp_moe = int(getattr(pool0, "tp_moe", 1))
        if self.tp_moe > 1:
            self.ep_n = 1
        else:
            ep_en = (os.environ.get("PFL_EP2", "0") == "1" or os.environ.get("PFL_EP4", "0") == "1"
                     or int(os.environ.get("CROUTE_EP_N", "1")) == ND)
            self.ep_n = ND if (ND > 1 and ep_en) else 1
            assert ND == 1 or self.ep_n == ND, "PFL_MOE_FAST requires ND == 1, PFL_EP2=1/PFL_EP4=1, or tp_moe>1"
        import ink_bsdec as BD
        self.m = model
        self.mc = model.mc
        self.mesh = model.mc.mesh
        self.bd = BD.BsDec(self.mesh)
        g = self.mesh.compute_with_storage_grid_size()
        self.nc = g.x * g.y
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(self.nc)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        # Prebuild static per-core [core_id] RuntimeArgs ONCE (all per-call args use common_runtime_args!)
        self._core_id_rta = ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores):
            self._core_id_rta[c.x][c.y] = [i]

        self.fid = os.environ.get("PFL_PFG_FID", "LoFi")
        self.wd = int(os.environ.get("PFL_PFG_WD", "4"))
        self.native_bf4 = os.environ.get("PFL_MOE_NATIVE_BF4", "0") == "1"
        self.native_mode = os.environ.get("PFL_MOE_NATIVE_MODE", "bf4_bf8").lower()
        self.native_src = os.environ.get("PFL_MOE_NATIVE_SRC", "bs").lower()
        self.native_drop_bs = os.environ.get("PFL_MOE_NATIVE_DROP_BS", "0") == "1"
        self.v5 = self.native_bf4 or (os.environ.get("PFL_MOE_V5", "0") == "1")
        self.decode_fast = os.environ.get("PFL_PFG_DECODE_FAST", "0") == "1"
        self.croute_small = os.environ.get("PFL_CROUTE_SMALL", "0") == "1"
        self.croute_v4 = os.environ.get("PFL_CROUTE_V4", "0") == "1"
        self.gu_fast = os.environ.get("PFL_GU_FAST", "0") == "1"
        self.gu_np5_fix = os.environ.get("PFL_GU_NP5_FIX", "0") == "1"
        self.sh_fuse_bf8 = os.environ.get("PFL_SH_FUSE_BF8", "0") == "1"
        self.sh_fuse_mcast = os.environ.get("PFL_SH_FUSE_MCAST", "0") == "1"
        self.gudn_fuse = os.environ.get("PFL_PFG_GUDN_FUSE", "1") == "1"
        self.gudn_l1_io = os.environ.get("PFL_GUDN_L1_IO", "1") == "1"
        self.gudn_2noc_w = os.environ.get("PFL_GUDN_2NOC_W", "0") == "1"
        self.route_sh_fuse_dec = os.environ.get("PFL_ROUTE_SH_FUSE_DEC", "1") == "1"
        self.rt17_croute = os.environ.get("PFL_RT17_CROUTE", "0") == "1"
        self.gudn_fuse_urm = os.environ.get("PFL_GUDN_FUSE_URM", "0") == "1"
        self.dn_pipe_w = os.environ.get("PFL_DN_PIPE_W", "0") == "1"
        self.dn_valid_wr = os.environ.get("PFL_DN_VALID_WR", "0") == "1"
        _shf_tp_ok = (self.tp_moe == 1) or (
            (os.environ.get("PFL_MOE_SHFUSE_TP", "0") == "1" or self.decode_fast)
            and ((2 * (I // self.tp_moe)) % 32 == 0)
        )
        self.shfuse = self.v5 and _shf_tp_ok and (os.environ.get("PFL_MOE_SHFUSE", "0") == "1")
        v4 = self.v5 or (os.environ.get("PFL_MOE_V4", "0") == "1")
        if self.tp_moe == 1:
            ep_def = "4" if os.environ.get("PFL_EP4", "0") == "1" else ("2" if os.environ.get("PFL_EP2", "0") == "1" else str(self.ep_n))
            self.ep_n = int(os.environ.get("CROUTE_EP_N", ep_def))
        self.ep_card = int(os.environ.get("PFL_EP_CARD", os.environ.get("PFL_EP2_CARD", "0"))) if self.ep_n > 1 else 0
        self.croute = (
            ((E == 256 and K == 8) and (v4 or (os.environ.get("PFL_MOE_CROUTE", "0") == "1") or (self.ep_n > 1)))
            or ((E == 512 and K == 10) and (os.environ.get("PFL_MOE_CROUTE", "0") == "1"))
        )
        self.sp_route = (os.environ.get("PFL_MOE_SP_ROUTE", "0") == "1") and self.croute and (self.ep_n in (2, 4))
        self._sp_ag = None
        self._sp_cb_cache = {}
        self.nopack = v4 or (os.environ.get("PFL_PFG_NOPACK", "0") == "1")
        self.dn_rm = v4 or (os.environ.get("PFL_PFG_DN_RM", "0") == "1")
        self.bfp8a = v4 or (os.environ.get("PFL_PFG_BFP8A", "0") == "1")
        self.dn_sw = int(os.environ.get("PFL_PFG_DN_SW", "8"))
        self.gu_d3 = int(os.environ.get("PFL_PFG_GU_D3", "8"))
        self.pk_blk = int(os.environ.get("PFL_MOEPACK_BLK", "32" if (self.bfp8a and not self.nopack) else "16"))
        self.cb_blk = int(os.environ.get("PFL_MOECOMB_BLK", "16" if self.v5 else ("32" if v4 else "8")))
        if HT % self.cb_blk != 0:
            self.cb_blk = max(d for d in (32, 20, 16, 8, 4) if HT % d == 0 and d % 4 == 0)
        self.route_fast = os.environ.get("PFL_ROUTE_FAST", "0") == "1"
        self.moe_cq1 = os.environ.get("PFL_MOE_CQ1", "0") == "1"
        self._tp_plan = {}
        self._cq1_bufs = {}
        self._cq1_ev_done = None
        self._cxy_dev = None
        self._c0_wc = self.mesh.worker_core_from_logical_core(self.cores[0])
        self._croute_sems = None
        self._route_pc_cache = {}
        self._rf_w = {}
        self._rf_ck_cache = {}
        self._rf_pc_cache = {}
        self._sh_swiglu_plan_cache = {}
        self._rt17_cr_runners = {}
        self._rt17_cr_w = {}
        self._all_mcast_rects = None
        if self.croute:
            cxy_base = np.zeros(128, dtype=np.uint32)
            for i, c in enumerate(self.cores):
                wc = self.mesh.worker_core_from_logical_core(c)
                cxy_base[i] = (wc.x & 0xFFFF) | ((wc.y & 0xFFFF) << 16)
            self._c0_wc = self.mesh.worker_core_from_logical_core(self.cores[0])
            nd = self.mesh.get_num_devices()
            if self.ep_n > 1 and nd >= self.ep_n:
                rows = []
                for card_id in range(nd):
                    r = cxy_base.copy()
                    r[127] = card_id % self.ep_n
                    rows.append(r)
                cxy_t = torch.from_numpy(np.stack(rows, axis=0).view(np.int32)).reshape(nd, 128).contiguous()
                self._cxy_dev = ttnn.from_torch(
                    cxy_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                    mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
                )
            else:
                if self.ep_n > 1:
                    cxy_base[127] = self.ep_card
                self._cxy_dev = ttnn.from_torch(
                    torch.from_numpy(cxy_base.view(np.int32)).reshape(1, 128).contiguous(),
                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                )
            self._croute_sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=self.crs, initial_value=0) for s in range(5)]
        # Dual-NOC spatial splits (quad for pfg_gu_gather; left/right for pfg_dn_rm, untilize_rm, moecomb_v5)
        self._dual_quad = None
        self._dual_lr = None
        self._urm_cbs = None
        self._urm_cc = None
        self._cb_cb_v5 = None
        self._native_w = {}
        self._topo_urm = None
        self._topo_dn = None
        self._topo_mc = None
        self._cc_bf = None
        self._ws_sem0 = None
        self._ws_sems3 = None
        if self.v5:
            gx, gy = g.x, g.y
            dm_r0_n0 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
            dm_r0_n1 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1)
            dm_r1_n1 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)
            dm_r1_n0 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
            def _mk_dual(crs_a, crs_b, in_a):
                ra, rb = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for i, c in enumerate(self.cores):
                    if in_a(c): ra[c.x][c.y] = [i]
                    else: rb[c.x][c.y] = [i]
                def _dkd(src, cta0, cta1, crta, dfs=[]):
                    mk = lambda crs, cta, rta_, cfg: ttnn.KernelDescriptor(
                        kernel_source=f"{_KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=crs, compile_time_args=cta, runtime_args=rta_, common_runtime_args=crta, config=cfg, defines=dfs,
                    )
                    return [
                        mk(crs_a, cta0, ra, dm_r0_n0), mk(crs_b, cta0, rb, dm_r0_n1),
                        mk(crs_a, cta1, ra, dm_r1_n1), mk(crs_b, cta1, rb, dm_r1_n0),
                    ]
                return _dkd
            crs_qa = ttnn.CoreRangeSet([
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx // 2 - 1, gy // 2 - 1)),
                ttnn.CoreRange(ttnn.CoreCoord(gx // 2, gy // 2), ttnn.CoreCoord(gx - 1, gy - 1)),
            ])
            crs_qb = ttnn.CoreRangeSet([
                ttnn.CoreRange(ttnn.CoreCoord(gx // 2, 0), ttnn.CoreCoord(gx - 1, gy // 2 - 1)),
                ttnn.CoreRange(ttnn.CoreCoord(0, gy // 2), ttnn.CoreCoord(gx // 2 - 1, gy - 1)),
            ])
            self._dual_quad = _mk_dual(crs_qa, crs_qb, lambda c: (c.x < gx // 2) == (c.y < gy // 2))
            crs_la = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx // 2 - 1, gy - 1))])
            crs_lb = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(gx // 2, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
            self._dual_lr = _mk_dual(crs_la, crs_lb, lambda c: c.x < gx // 2)
            self._urm_cbs = [self._mk_cb(0, 2 * 16, ttnn.bfloat16, 2048), self._mk_cb(16, 2 * 16, ttnn.bfloat16, 2048)]
            self._urm_cbs_bf8 = [self._mk_cb(0, 2 * 16, ttnn.bfloat8_b, 1088), self._mk_cb(16, 2 * 16, ttnn.bfloat16, 2048)]
            self._urm_cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, math_approx_mode=False)
            self._cb_cb_v5 = [
                self._mk_cb(0, 2 * self.cb_blk, ttnn.bfloat16, 2048),
                self._mk_cb(1, 2 * K, ttnn.bfloat16, 2048),
                self._mk_cb(2, 1, ttnn.uint32, 32 * K * 4),
                self._mk_cb(3, 1, ttnn.bfloat16, 32 * K * 2),
                self._mk_cb(4, 4, ttnn.uint32, 64),
                self._mk_cb(24, K * self.cb_blk, ttnn.bfloat16, 2048),
                self._mk_cb(16, 2 * self.cb_blk, ttnn.bfloat16, 2048),
            ]
            self._cb_cb_v5_shf_map = {}
            for _sho_b8 in (False, True):
                for _out_b8 in (False, True):
                    self._cb_cb_v5_shf_map[(_sho_b8, _out_b8)] = [
                        self._mk_cb(0, 2 * self.cb_blk, ttnn.bfloat16, 2048),
                        self._mk_cb(1, 2 * K, ttnn.bfloat16, 2048),
                        self._mk_cb(2, 1, ttnn.uint32, 32 * K * 4),
                        self._mk_cb(3, 1, ttnn.bfloat16, 32 * K * 2),
                        self._mk_cb(4, 4, ttnn.uint32, 64),
                        self._mk_cb(5, 2 * self.cb_blk, ttnn.bfloat8_b if _sho_b8 else ttnn.bfloat16, 1088 if _sho_b8 else 2048),
                        self._mk_cb(6, 2, ttnn.bfloat16, 2048),
                        self._mk_cb(7, 2, ttnn.bfloat16, 2048),
                        self._mk_cb(24, K * self.cb_blk, ttnn.bfloat16, 2048),
                        self._mk_cb(16, 2 * self.cb_blk, ttnn.bfloat8_b if _out_b8 else ttnn.bfloat16, 1088 if _out_b8 else 2048),
                    ]
            self._cb_cb_v5_shf = self._cb_cb_v5_shf_map[(False, False)]
            self._cb_cb_v5_shf_bf8 = self._cb_cb_v5_shf_map[(False, True)]
            def _mk_topo_lr(ay):
                ws = [max(1, int(round(max(0.35, 1.0 + ay * (c.y - (gy - 1) * 0.5) / ((gy - 1) * 0.5)) * 100))) for c in self.cores]
                wtot = sum(ws)
                ra_t, rb_t, rf_t = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                acc_w = 0
                for i, c in enumerate(self.cores):
                    v = [i, acc_w, acc_w + ws[i], wtot]
                    acc_w += ws[i]
                    rf_t[c.x][c.y] = v
                    if c.x < gx // 2: ra_t[c.x][c.y] = v
                    else: rb_t[c.x][c.y] = v
                def _dkd_t(src, cta0, cta1, crta, dfs=[]):
                    mk = lambda crs, cta, rta_, cfg: ttnn.KernelDescriptor(
                        kernel_source=f"{_KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=crs, compile_time_args=cta, runtime_args=rta_, common_runtime_args=crta, config=cfg, defines=dfs,
                    )
                    return [
                        mk(crs_la, cta0, ra_t, dm_r0_n0), mk(crs_lb, cta0, rb_t, dm_r0_n1),
                        mk(crs_la, cta1, ra_t, dm_r1_n1), mk(crs_lb, cta1, rb_t, dm_r1_n0),
                    ]
                return _dkd_t, rf_t
            self._topo_urm = _mk_topo_lr(float(os.environ.get("PFL_TOPO_AY_URM", "0.70")))
            self._topo_dn  = _mk_topo_lr(float(os.environ.get("PFL_TOPO_AY_DN",  "0.78")))
            self._topo_mc  = _mk_topo_lr(float(os.environ.get("PFL_TOPO_AY_MC",  "0.40")))
            if self.native_bf4:
                self._cc_bf = ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False
                )
                self._cc_bf_approx = ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=True
                )
                self._ws_sem0 = [ttnn.SemaphoreDescriptor(id=0, initial_value=0, core_ranges=self.crs)]
                self._ws_sems3 = [ttnn.SemaphoreDescriptor(id=s, initial_value=0, core_ranges=self.crs) for s in range(3)]
        self._route_ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        _rt_fid_s = os.environ.get("PFL_ROUTE_FID", "")
        _rt_fp32 = os.environ.get("PFL_ROUTE_FP32", "0") == "1"
        self._route_ckc_dec = ttnn.WormholeComputeKernelConfig(
            math_fidelity=getattr(ttnn.MathFidelity, _rt_fid_s) if _rt_fid_s else ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=_rt_fp32,
            packer_l1_acc=True,
        )
        self._cm = {}          # phase ("gu"/"dn") -> active cmax (reduced on L1 clash)
        self._gt = {}          # (L, "gu"|"dn") -> [E, 64] fp32 device tensor
        self._cb_cache = {}
        self._cc_pk = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False
        )
        self._cc_cb = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        self._cc_cb_bf8 = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        self._cc_cb_bf8.bfp8_pack_precise = True
        self._cc_cb_bf16 = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False
        )
        self._cc_cb_bf16_bf8 = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False
        )
        self._cc_cb_bf16_bf8.bfp8_pack_precise = True
        self._cc_pfg = self.bd._cc()
        self._rcfg = ttnn.ReaderConfigDescriptor()
        self._wcfg = ttnn.WriterConfigDescriptor()
        self._cb_pk_map = {
            False: [
                self._mk_cb(0, 2 * self.pk_blk, ttnn.bfloat16, 2048),
                self._mk_cb(1, 1, ttnn.uint32, 128),
                self._mk_cb(16, 2 * self.pk_blk, ttnn.bfloat16, 2048),
            ],
            True: [
                self._mk_cb(0, 2 * self.pk_blk, ttnn.bfloat16, 2048),
                self._mk_cb(1, 1, ttnn.uint32, 128),
                self._mk_cb(16, 2 * self.pk_blk, ttnn.bfloat8_b, 1088),
            ],
        }
        self._cb_cb = [
            self._mk_cb(0, 2 * self.cb_blk, ttnn.bfloat16, 2048),
            self._mk_cb(1, K, ttnn.bfloat16, 2048),
            self._mk_cb(2, 1, ttnn.uint32, 32 * K * 4),
            self._mk_cb(3, 1, ttnn.bfloat16, 32 * K * 2),
            self._mk_cb(24, K * self.cb_blk, ttnn.bfloat16, 2048),
            self._mk_cb(16, 2 * self.cb_blk, ttnn.bfloat16, 2048),
        ]
        self.tm = {}
        self.stats = dict(blocks=0, ring_blocks=0, slots=0)
        self.sync = os.environ.get("FLASH_MOE_SYNC", "0") == "1"
        self.split = os.environ.get("FLASH_MOE_SPLIT", "0") == "1"
        self.sh_out = None
        v4_tags = [k for k, on in (("V5", self.v5), ("SHFUSE", self.shfuse), ("CROUTE", self.croute), ("NOPACK", self.nopack), ("DN_RM", self.dn_rm), ("BFP8A", self.bfp8a), ("DEC_FAST", self.decode_fast), ("CR_SMALL", self.croute_small), ("CR_V4", self.croute_v4), ("GU_FAST", self.gu_fast), ("NP5_FIX", self.gu_np5_fix), ("SH_BF8", self.sh_fuse_bf8), ("SH_MCAST", self.sh_fuse_mcast), ("GUDN_FUSE", self.gudn_fuse), ("L1_IO", self.gudn_l1_io), ("2NOC_W", self.gudn_2noc_w), ("RF_DEC", self.route_sh_fuse_dec), ("RT17_CR", self.rt17_croute), ("FUSE_URM", self.gudn_fuse_urm), ("DN_PIPE", self.dn_pipe_w), ("DN_VWR", self.dn_valid_wr)) if on]
        if self.native_bf4:
            v4_tags.append(f"NATIVE_{self.native_mode.upper()}_{self.native_src.upper()}")
        if self.ep_n > 1:
            v4_tags.append(f"EP{self.ep_n}")
        v4_str = ("+" + "+".join(v4_tags)) if v4_tags else ""
        print(
            f"[LEVER PFL_MOE_FAST active] PfgMoE (bsfp4 PFG_SELF+DEC4+INSILU{v4_str}, fid={self.fid}, wd={self.wd}, "
            f"moepack={self.pk_blk}, moecomb={self.cb_blk})",
            flush=True,
        )

    def _mk_cb(self, idx, n, fmt, pg):
        return ttnn.CBDescriptor(
            total_size=n * pg,
            core_ranges=self.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=pg)],
        )

    def _pfg_cbs(self, KT, NCOL, NSO, cmax, rowb, a_bfp8=False, o_bfp8=False):
        key = ("pfg", KT, NCOL, NSO, cmax, rowb, a_bfp8, o_bfp8)
        cbs = self._cb_cache.get(key)
        if cbs is None:
            B16 = ttnn.bfloat16
            RBK = 8
            BT = self.bd.bt
            cnt_bytes = (E + 32) * 4
            a_dt, a_pg = (ttnn.bfloat8_b, 1088) if a_bfp8 else (B16, 2048)
            o_dt, o_pg = (ttnn.bfloat8_b, 1088) if o_bfp8 else (B16, 2048)
            cbs = [
                self._mk_cb(0, RBK * BT, ttnn.bfloat4_b, 512),
                self._mk_cb(1, 2 * NSO, ttnn.DataType.FP8_E4M3, 1024),
                self._mk_cb(2, cmax * KT, a_dt, a_pg),
                self._mk_cb(3, 2, ttnn.float32, 4096),
                self._mk_cb(7, 16, B16, 2048),
                self._mk_cb(16, 2, o_dt, o_pg),
                self._mk_cb(25, NSO, B16, 2048),
                self._mk_cb(26, NCOL * KT, B16, 2048),
                self._mk_cb(27, 4, B16, 2048),
                self._mk_cb(28, 2, B16, 2048),
                self._mk_cb(5, 1, ttnn.uint32, rowb),
                self._mk_cb(6, 1, ttnn.uint32, rowb),
                self._mk_cb(8, 1, ttnn.uint32, rowb),
                self._mk_cb(9, 1, ttnn.uint32, cnt_bytes),
                self._mk_cb(10, 1, ttnn.uint32, cnt_bytes),
            ]
            self._cb_cache[key] = cbs
        return cbs

    def _t(self, k, t0):
        if self.split:
            ttnn.synchronize_device(self.mesh)
        self.tm[k] = self.tm.get(k, 0.0) + time.time() - t0

    def _gtable(self, L, which):
        key = (L, which)
        gt = self._gt.get(key)
        if gt is None:
            gt = _make_gtable(self.mesh, L, which)
            self._gt[key] = gt
        return gt

    def _plan(self, idx, w, valid, C):
        """Fast vectorized host routing layout for valid tokens -> gidx, back, wt, counts, nslot."""
        if os.environ.get("PFL_MOE_CPLAN", "1") == "1" and E <= 256:
            import pf_fast_c
            return pf_fast_c.moe_plan_fast(idx, w, valid, C, K, E)
        idx_u = idx[:valid].reshape(-1).astype(np.uint8 if E <= 256 else np.uint16, copy=False)
        w_v = w[:valid].astype(np.float32, copy=False)
        counts = np.bincount(idx_u, minlength=E).astype(np.int32)
        nslots_e = (counts + 31) >> 5
        nslot = int(nslots_e.sum())

        order = np.argsort(idx_u, kind="stable").astype(np.int32)
        t_s = order // K
        k_s = (order & 7) if K == 8 else (order % K)
        e_s = idx_u[order]

        e_starts = np.empty(E, dtype=np.int32)
        e_starts[0] = 0
        np.cumsum(counts[:-1], out=e_starts[1:])
        slot_starts = np.empty(E, dtype=np.int32)
        slot_starts[0] = 0
        np.cumsum(nslots_e[:-1], out=slot_starts[1:])

        dst_row = ((slot_starts[e_s] << 5) + (np.arange(len(order), dtype=np.int32) - e_starts[e_s])).astype(np.uint32)

        gidx_np = np.full(nslot * 32, 0xFFFFFFFF, dtype=np.uint32)
        gidx_np[dst_row] = t_s.astype(np.uint32)

        back_np = np.full((C, K), 0xFFFFFFFF, dtype=np.uint32)
        back_np[t_s, k_s] = dst_row

        wt_np = np.zeros((C, K), dtype=np.float32)
        wt_np[:valid] = w_v

        cnt_buf = np.zeros(E + 32, dtype=np.uint32)
        cnt_buf[:E] = counts.astype(np.uint32)
        cnt_buf[E] = nslot
        cnt_buf[E + 1] = 0

        return gidx_np, back_np, wt_np, cnt_buf, nslot

    def _run_moepack(self, x_rm, gidx, nslot):
        blk = self.pk_blk
        o_dt = ttnn.bfloat8_b if self.bfp8a else ttnn.bfloat16
        xs = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, nslot, 32, H]), o_dt, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct = [HT, blk, self.nc] + acc(x_rm, gidx, xs)
        crta_dm = [x_rm.buffer_address(), gidx.buffer_address(), xs.buffer_address(), nslot]
        crta_cp = [nslot]
        dm_defs = [("MOEPACK_BFP8", "1")] if self.bfp8a else []
        kd = lambda src, cta, crta, cfg, d_=[]: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=cta,
            runtime_args=self._core_id_rta,
            common_runtime_args=crta,
            config=cfg,
            defines=d_,
        )
        pd = ttnn.ProgramDescriptor(
            kernels=[
                kd("moepack_dm.cpp", [0] + ct, crta_dm, self._rcfg, dm_defs),
                kd("moepack_dm.cpp", [1] + ct, crta_dm, self._wcfg, dm_defs),
                kd("moepack_compute.cpp", [HT, blk, self.nc], crta_cp, self._cc_pk),
            ],
            semaphores=[],
            cbs=self._cb_pk_map[bool(self.bfp8a)],
        )
        ttnn.generic_op([x_rm, gidx, xs], pd)
        return xs

    def _run_croute_small_e512(self, lgd, valid, C, lg_stride, lg_col0, l1_out=False, compact_y=False):
        """Opt-in PFL_CROUTE_SMALL=1 / PFL_PFG_DECODE_FAST=1: L1-staged Dual-NOC top-10 + Dual-NOC Core-0 planner (C<=512, E=512, K=10)."""
        MT = C // 32
        SMAX = (C * K) // 32 + E
        cptr = 16 if MT <= 4 else (8 if MT <= 8 else 4)
        rpt = 16 // cptr
        n_work = MT * cptr
        out_mc = ttnn.L1_MEMORY_CONFIG if l1_out else ttnn.DRAM_MEMORY_CONFIG
        gidx = ttnn.allocate_tensor_on_device(ttnn.Shape([SMAX, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, out_mc)
        back = ttnn.allocate_tensor_on_device(ttnn.Shape([MT, 32 * K]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, out_mc)
        wt = ttnn.allocate_tensor_on_device(ttnn.Shape([MT, 32 * K]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, out_mc)
        cnt = ttnn.allocate_tensor_on_device(ttnn.Shape([1, E + 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, out_mc)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct_base = [self.nc, cptr, rpt, SMAX] + acc(lgd, gidx, back, wt, cnt)
        crta = [
            lgd.buffer_address(), gidx.buffer_address(), back.buffer_address(), wt.buffer_address(), cnt.buffer_address(),
            MT, valid, self._c0_wc.x, self._c0_wc.y,
        ]
        rta_key = ("croute_small_rta_v3", MT, cptr)
        rta = self._cb_cache.get(rta_key)
        if rta is None:
            wcs = [self.mesh.worker_core_from_logical_core(c) for c in self.cores]
            rta = ttnn.RuntimeArgs()
            for i, c in enumerate(self.cores):
                if i < n_work:
                    rt_i = i // cptr
                    lc_i = i - rt_i * cptr
                    sc = wcs[rt_i * cptr]
                    if lc_i == 0:
                        sibs = [
                            (wcs[rt_i * cptr + s].x & 0xFFFF) | ((wcs[rt_i * cptr + s].y & 0xFFFF) << 16)
                            for s in range(1, cptr)
                        ]
                        rta[c.x][c.y] = [i, sc.x, sc.y] + sibs
                    else:
                        rta[c.x][c.y] = [i, sc.x, sc.y]
                else:
                    rta[c.x][c.y] = [i, 0, 0]
            self._cb_cache[rta_key] = rta
        cb_key = ("croute_small_e512_v3", C, rpt, SMAX, bool(compact_y))
        cbs = self._cb_cache.get(cb_key)
        if cbs is None:
            pkt_bytes = (2 * rpt * 64 + 512 + 63) & ~63
            cb3_bytes = (E + 32 + (2 * E if compact_y else E)) * 4
            cbs = [
                self._mk_cb(0, 1, ttnn.uint32, 32768),
                self._mk_cb(1, 1, ttnn.uint32, pkt_bytes),
                self._mk_cb(2, 1, ttnn.uint32, C * 64),
                self._mk_cb(3, 1, ttnn.uint32, cb3_bytes),
                self._mk_cb(4, 1, ttnn.uint32, MT * (640 + 1280)),
                self._mk_cb(5, 1, ttnn.uint32, SMAX * 128),
                self._mk_cb(6, 1, ttnn.uint32, 64),
                self._mk_cb(7, 2, ttnn.uint32, 64),
                self._mk_cb(8, 1, ttnn.uint32, 64),
            ]
            self._cb_cache[cb_key] = cbs
        et_def = E // 32
        cr_defs = []
        if compact_y:
            cr_defs.append(("CROUTE_COMPACT_Y", "1"))
        if lg_stride != et_def or lg_col0 != 0:
            cr_defs.append(("LG_STRIDE", str(lg_stride)))
            cr_defs.append(("LG_COL0", str(lg_col0)))
        kd = lambda role, cfg: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/croute_q4_small_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[role] + ct_base,
            runtime_args=rta,
            common_runtime_args=crta,
            config=cfg,
            defines=cr_defs,
        )
        pd = ttnn.ProgramDescriptor(
            kernels=[kd(0, self._rcfg), kd(1, self._wcfg)],
            semaphores=self._croute_sems[:2],
            cbs=cbs,
        )
        ttnn.generic_op([lgd, gidx, back, wt, cnt], pd)
        return gidx, back, wt, cnt, SMAX

    def _run_croute_v4_e512(self, lgd, valid, C, lg_stride, lg_col0):
        """Opt-in PFL_CROUTE_V4=1: Hardware NOC_0 multicast LGD + unsorted min-tracker top-10 + dedicated Dual-NOC planner (C<=512, E=512, K=10)."""
        MT = C // 32
        SMAX = (C * K) // 32 + E
        cptr = 16 if MT <= 4 else (8 if MT <= 8 else 4)
        rpt = 16 // cptr
        n_thr = 2 * MT * cptr
        gidx = ttnn.allocate_tensor_on_device(ttnn.Shape([SMAX, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        back = ttnn.allocate_tensor_on_device(ttnn.Shape([MT, 32 * K]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        wt = ttnn.allocate_tensor_on_device(ttnn.Shape([MT, 32 * K]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        cnt = ttnn.allocate_tensor_on_device(ttnn.Shape([1, E + 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct_base = [cptr, rpt, SMAX] + acc(lgd, gidx, back, wt, cnt)

        plan_key = ("croute_v4_plan", MT, cptr)
        plan = self._cb_cache.get(plan_key)
        if plan is None:
            def phys(lx, ly):
                wc = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))
                return wc.x, wc.y
            pl_xy = (4, 0)
            pl_px, pl_py = phys(*pl_xy)
            worker_info = {}  # (lx, ly) -> (rt, lc, rects_list)
            for rt_i in range(MT):
                if cptr == 16:
                    y0, y1 = 2 * rt_i, 2 * rt_i + 1
                    w_coords = [(x, y) for y in (y0, y1) for x in (0, 1, 2, 3)]
                    e_coords = [(x, y) for y in (y0, y1) for x in (7, 8, 9, 10)]
                    rect_specs = [((0, y0), (3, y1), 7), ((7, y0), (10, y1), 8)]
                    all_c = w_coords + e_coords
                elif cptr == 8:
                    y0 = rt_i
                    w_coords = [(x, y0) for x in (0, 1, 2, 3)]
                    e_coords = [(x, y0) for x in (7, 8, 9, 10)]
                    rect_specs = [((0, y0), (3, y0), 3), ((7, y0), (10, y0), 4)]
                    all_c = w_coords + e_coords
                else:
                    if rt_i < 8:
                        y0 = rt_i
                        all_c = [(x, y0) for x in (0, 1, 2, 3)]
                        rect_specs = [((0, y0), (3, y0), 3)]
                    else:
                        y0 = rt_i - 8
                        all_c = [(x, y0) for x in (7, 8, 9, 10)]
                        rect_specs = [((7, y0), (10, y0), 3)]
                phys_rects = []
                for (lx0, ly0), (lx1, ly1), nd in rect_specs:
                    px0, py0 = phys(lx0, ly0)
                    px1, py1 = phys(lx1, ly1)
                    assert px1 - px0 == lx1 - lx0 and py1 - py0 == ly1 - ly0, (
                        f"croute_v4 non-contiguous mcast rect ({lx0},{ly0})..({lx1},{ly1}) -> ({px0},{py0})..({px1},{py1})"
                    )
                    assert not (px0 <= pl_px <= px1 and py0 <= pl_py <= py1), "Planner core collides with mcast rect"
                    phys_rects.append((px0, py0, px1, py1, nd))
                for lc_i, xy in enumerate(all_c):
                    worker_info[xy] = (rt_i, lc_i, phys_rects if lc_i == 0 else [])
            rta = ttnn.RuntimeArgs()
            for c in self.cores:
                xy = (c.x, c.y)
                if xy == pl_xy:
                    rta[c.x][c.y] = [0, 1, 0, 0, 0] + [0] * 10
                elif xy in worker_info:
                    rt_i, lc_i, rects = worker_info[xy]
                    flat = []
                    for ri in range(2):
                        flat.extend(rects[ri] if ri < len(rects) else (0, 0, 0, 0, 0))
                    rta[c.x][c.y] = [1, 0, rt_i, lc_i, len(rects)] + flat
                else:
                    rta[c.x][c.y] = [0, 0, 0, 0, 0] + [0] * 10
            plan = (rta, pl_px, pl_py)
            self._cb_cache[plan_key] = plan
        rta, pl_px, pl_py = plan

        crta = [
            lgd.buffer_address(), gidx.buffer_address(), back.buffer_address(), wt.buffer_address(), cnt.buffer_address(),
            MT, valid, pl_px, pl_py, n_thr,
        ]
        cb_key = ("croute_v4_cbs", C, rpt, SMAX)
        cbs = self._cb_cache.get(cb_key)
        if cbs is None:
            pkt_bytes = max(512, (2 * rpt * 64 + 64 + 63) & ~63)
            cbs = [
                self._mk_cb(0, 1, ttnn.uint32, 32768),
                self._mk_cb(1, 1, ttnn.uint32, pkt_bytes),
                self._mk_cb(2, 1, ttnn.uint32, C * 64),
                self._mk_cb(3, 1, ttnn.uint32, (E + 32 + E) * 4),
                self._mk_cb(4, 1, ttnn.uint32, MT * (640 + 1280)),
                self._mk_cb(5, 1, ttnn.uint32, SMAX * 128),
                self._mk_cb(6, 1, ttnn.uint32, 64),
                self._mk_cb(7, 2, ttnn.uint32, 64),
                self._mk_cb(8, 1, ttnn.uint32, 64),
            ]
            self._cb_cache[cb_key] = cbs
        et_def = E // 32
        cr_defs = []
        if lg_stride != et_def or lg_col0 != 0:
            cr_defs.append(("LG_STRIDE", str(lg_stride)))
            cr_defs.append(("LG_COL0", str(lg_col0)))
        kd = lambda role, cfg: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/croute_q4_v4_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[role] + ct_base,
            runtime_args=rta,
            common_runtime_args=crta,
            config=cfg,
            defines=cr_defs,
        )
        pd = ttnn.ProgramDescriptor(
            kernels=[kd(0, self._rcfg), kd(1, self._wcfg)],
            semaphores=self._croute_sems[:2],
            cbs=cbs,
        )
        ttnn.generic_op([lgd, gidx, back, wt, cnt], pd)
        return gidx, back, wt, cnt, SMAX

    def _run_croute_q4(self, lgd, valid, C, lg_stride=None, lg_col0=0, l1_out=False, compact_y=False):
        e512 = (E == 512 and K == 10)
        et_def = E // 32
        if lg_stride is None:
            lg_stride = et_def
        if e512 and self.ep_n == 1 and C <= 512:
            if self.croute_v4 and not (l1_out or compact_y):
                return self._run_croute_v4_e512(lgd, valid, C, lg_stride, lg_col0)
            if self.croute_small or self.decode_fast or l1_out or compact_y:
                return self._run_croute_small_e512(lgd, valid, C, lg_stride, lg_col0, l1_out=l1_out, compact_y=compact_y)
        MT = C // 32
        SMAX = (C * K) // 32 + E
        GIDX_SLOTS = (C * K) // 32 + 8
        GRP_BUF_U32 = C * K + self.nc * 4
        nact = min(MT, self.nc)
        max_nr = (MT + nact - 1) // nact
        gidx = ttnn.allocate_tensor_on_device(ttnn.Shape([SMAX, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        back = ttnn.allocate_tensor_on_device(ttnn.Shape([MT, 32 * K]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        wt = ttnn.allocate_tensor_on_device(ttnn.Shape([MT, 32 * K]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        cnt = ttnn.allocate_tensor_on_device(ttnn.Shape([1, E + 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct_base = [self.nc, max_nr, GIDX_SLOTS, GRP_BUF_U32] + acc(lgd, self._cxy_dev, gidx, back, wt, cnt)
        crta = [
            lgd.buffer_address(), self._cxy_dev.buffer_address(), gidx.buffer_address(),
            back.buffer_address(), wt.buffer_address(), cnt.buffer_address(),
            MT, valid, nact, self._c0_wc.x, self._c0_wc.y,
        ]
        use_v6 = (not e512) and self.v5 and (os.environ.get("PFL_CROUTE_V6", "0") == "1")
        cb_key = ("croute", e512, self.v5, use_v6, C)
        cbs = self._cb_cache.get(cb_key)
        if cbs is None:
            gi_bytes = GRP_BUF_U32 * 4 + GIDX_SLOTS * 128
            if e512:
                bkt_bytes = ((max_nr * 32 * K + 64 * 4) * 4 + 63) & ~63
                lids_bytes = (max(640, max_nr * 640) + 63) & ~63
                cbs = [
                    self._mk_cb(0, 2 * et_def, ttnn.bfloat16, 2048),
                    self._mk_cb(1, 1, ttnn.uint32, 10240),
                    self._mk_cb(2, 1, ttnn.uint32, lids_bytes),
                    self._mk_cb(3, 1, ttnn.uint32, 4096),
                    self._mk_cb(4, 1, ttnn.uint32, bkt_bytes),
                    self._mk_cb(5, 1, ttnn.uint32, gi_bytes),
                    self._mk_cb(6, 1, ttnn.uint32, 36864),
                    self._mk_cb(7, 1, ttnn.uint32, 64),
                ]
            else:
                bkt_bytes = ((max_nr * 256 + (64 if use_v6 else 32) * 4) * 4 + 63) & ~63
                cbs = [
                    self._mk_cb(0, 16 if self.v5 else 8, ttnn.bfloat16, 2048),
                    self._mk_cb(1, 1, ttnn.uint32, 6144 if use_v6 else 4096),
                    self._mk_cb(2, 1, ttnn.uint32, max(256, max_nr * 256)),
                    self._mk_cb(3, 1, ttnn.uint32, 4096 if use_v6 else 2048),
                    self._mk_cb(4, 1, ttnn.uint32, bkt_bytes),
                    self._mk_cb(5, 1, ttnn.uint32, gi_bytes),
                    self._mk_cb(6, 1, ttnn.uint32, 12288),
                    self._mk_cb(7, 1, ttnn.uint32, 64),
                ]
                if use_v6:
                    cbs.append(self._mk_cb(8, 1, ttnn.uint32, 64))
            self._cb_cache[cb_key] = cbs
        cr_defs = [("CROUTE_EP_N", str(self.ep_n))] if self.ep_n > 1 else []
        if lg_stride != et_def or lg_col0 != 0:
            cr_defs.append(("LG_STRIDE", str(lg_stride)))
            cr_defs.append(("LG_COL0", str(lg_col0)))
        cr_src = "croute_q4_v5_e512_dm.cpp" if e512 else ("croute_q4_v6_dm.cpp" if use_v6 else ("croute_q4_v5_dm.cpp" if self.v5 else "croute_q4_dm.cpp"))
        kd = lambda role, cfg: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/{cr_src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[role] + ct_base,
            runtime_args=self._core_id_rta,
            common_runtime_args=crta,
            config=cfg,
            defines=cr_defs,
        )
        ks = [kd(0, self._rcfg), kd(1, self._wcfg)]
        if use_v6:
            cdefs = [("CROUTE_EP_N", str(self.ep_n))] if self.ep_n > 1 else []
            ks.append(ttnn.KernelDescriptor(
                kernel_source=f"{_KDIR}/croute_q4_v6_compute.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=[self.nc],
                runtime_args=self._core_id_rta,
                common_runtime_args=[MT, valid, nact],
                config=self._urm_cc,
                defines=cdefs,
            ))
        pd = ttnn.ProgramDescriptor(
            kernels=ks,
            semaphores=self._croute_sems,
            cbs=cbs,
        )
        ttnn.generic_op([lgd, self._cxy_dev, gidx, back, wt, cnt], pd)
        return gidx, back, wt, cnt, SMAX

    def _run_pfg_gu_gather(self, x_rm, gidx_dev, w, gt, cnt_dev, nslot, C, bfp8_out):
        key = "gu_g"
        default_cm = int(os.environ.get("PFL_PFG_CMAX_GU", "8" if C <= 2048 else "12"))
        while True:
            cmax = self._cm.get(key, default_cm)
            try:
                return self._launch_pfg_gu_gather(x_rm, gidx_dev, w, gt, cnt_dev, nslot, cmax, bfp8_out)
            except RuntimeError as e:
                msg = str(e)
                if ("clash" not in msg and "Out of Memory" not in msg) or cmax <= 1:
                    raise
                self._cm[key] = max(1, cmax - 2 if cmax > 4 else cmax // 2)
                print(f"[PFL_MOE_FAST] pfg_gu_gather: cmax {cmax} -> {self._cm[key]} (L1 clash fallback)", flush=True)

    def _launch_pfg_gu_gather(self, x_rm, gidx_dev, w, gt, cnt_dev, nslot, cmax, bfp8_out):
        K_, N_ = w.K, w.N
        KT, NT = K_ // 32, N_ // 32
        NP = NT // 2
        BT = self.bd.bt
        NSO = (KT + 15) // 16
        gt_blk = 16
        d3 = self.gu_d3
        RBK = 2 * d3
        o_dt, o_pg = (ttnn.bfloat8_b, 1088) if bfp8_out else (ttnn.bfloat16, 2048)
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, nslot, 32, NP * 32]), o_dt, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        RW = 512 if nslot <= 2500 else 768
        rowb = RW * 4
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        crta = [
            w.codes.buffer_address(), w.scales.buffer_address(), self.bd.sel.buffer_address(), gt.buffer_address(),
            x_rm.buffer_address(), out.buffer_address(), cnt_dev.buffer_address(), rowb, gidx_dev.buffer_address(),
        ]
        ct = [KT, NT, BT, w.spg, w.goff, gt_blk, cmax] + acc(w.codes, w.scales, self.bd.sel, gt, x_rm, out) + [RBK] + acc(cnt_dev, gidx_dev)
        dfs = [("PFX3_D", str(d3)), ("PFG_NC", str(self.nc)), ("PFG_NOWN", "1"), ("PFG_WD_NUM", str(self.wd))]
        if bfp8_out:
            dfs.append(("PFG_BFP8_OUT", "1"))
        cdefs = []
        if self.fid == "HiFi2":
            cdefs.append(("PFG_HIFI2", "1"))
        elif self.fid == "LoFi":
            cdefs.append(("PFG_LOFI", "1"))
        rm_depth = 2 if cmax >= 14 else 4
        cb_key = ("gu_g", KT, NSO, cmax, rowb, d3, bfp8_out, rm_depth)
        cbs = self._cb_cache.get(cb_key)
        if cbs is None:
            B16 = ttnn.bfloat16
            cnt_bytes = (E + 32) * 4
            cbs = [
                self._mk_cb(0, RBK * BT, ttnn.bfloat4_b, 512),
                self._mk_cb(1, 4 * NSO, ttnn.DataType.FP8_E4M3, 1024),
                self._mk_cb(2, cmax * KT, ttnn.bfloat8_b, 1088),
                self._mk_cb(3, 2, ttnn.float32, 4096),
                self._mk_cb(7, 16, B16, 2048),
                self._mk_cb(16, 2 * cmax, o_dt, o_pg),
                self._mk_cb(25, NSO, B16, 2048),
                self._mk_cb(26, 2 * KT, B16, 2048),
                self._mk_cb(27, 4, B16, 2048),
                self._mk_cb(29, rm_depth * gt_blk, B16, 2048),
                self._mk_cb(30, cmax, ttnn.uint32, 128),
                self._mk_cb(5, 1, ttnn.uint32, rowb),
                self._mk_cb(6, 1, ttnn.uint32, rowb),
                self._mk_cb(8, 1, ttnn.uint32, rowb),
                self._mk_cb(9, 1, ttnn.uint32, cnt_bytes),
                self._mk_cb(10, 1, ttnn.uint32, cnt_bytes),
            ]
            self._cb_cache[cb_key] = cbs
        kd = lambda src, cta, rt, cr, cfg, d_: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=cta, runtime_args=rt, common_runtime_args=cr, config=cfg, defines=d_,
        )
        if self.v5:
            dm_ks = self._dual_quad("pfg_gu_gather_dm.cpp", [0] + ct, [1] + ct, crta, dfs)
            cp_k = kd("pfg_gu_gather_v5_compute.cpp", [KT, NT, gt_blk, cmax], [], [], self._cc_pfg, cdefs)
            pd = ttnn.ProgramDescriptor(kernels=dm_ks + [cp_k], semaphores=[], cbs=cbs)
        else:
            pd = ttnn.ProgramDescriptor(
                kernels=[
                    kd("pfg_gu_gather_dm.cpp", [0] + ct, self._core_id_rta, crta, self._rcfg, dfs),
                    kd("pfg_gu_gather_dm.cpp", [1] + ct, self._core_id_rta, crta, self._wcfg, dfs),
                    kd("pfg_gu_gather_compute.cpp", [KT, NT, gt_blk, cmax], [], [], self._cc_pfg, cdefs),
                ],
                semaphores=[],
                cbs=cbs,
            )
        ttnn.generic_op([w.codes, w.scales, self.bd.sel, gt, x_rm, out, cnt_dev, gidx_dev], pd)
        return out

    def _run_pfg_dn_rm(self, mid, w, gt, cnt_dev, nslot, C):
        key = "dn_rm"
        bfp8_a = (mid.dtype == ttnn.bfloat8_b)
        default_cm = int(os.environ.get("PFL_PFG_CMAX_DN", "15" if bfp8_a else "12"))
        while True:
            cmax = self._cm.get(key, default_cm)
            try:
                return self._launch_pfg_dn_rm(mid, w, gt, cnt_dev, nslot, cmax, bfp8_a)
            except RuntimeError as e:
                msg = str(e)
                if ("clash" not in msg and "Out of Memory" not in msg) or cmax <= 1:
                    raise
                self._cm[key] = max(1, cmax - 2 if cmax > 4 else cmax // 2)
                print(f"[PFL_MOE_FAST] pfg_dn_rm: cmax {cmax} -> {self._cm[key]} (L1 clash fallback)", flush=True)

    def _launch_pfg_dn_rm(self, mid, w, gt, cnt_dev, nslot, cmax, bfp8_a):
        K_, N_ = w.K, w.N
        KT, NT = K_ // 32, N_ // 32
        BT = self.bd.bt
        NSO = (KT + 15) // 16
        sw = self.dn_sw
        y_rm = ttnn.allocate_tensor_on_device(
            ttnn.Shape([nslot * 32, N_]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        RW = 256 if nslot <= 2500 else 384
        rowb = RW * 4
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        crta = [
            w.codes.buffer_address(), w.scales.buffer_address(), self.bd.sel.buffer_address(), gt.buffer_address(),
            mid.buffer_address(), y_rm.buffer_address(), cnt_dev.buffer_address(), rowb,
        ]
        D3 = 4
        RBK = 2 * D3
        ct = [KT, NT, BT, w.spg, w.goff, sw, cmax] + acc(w.codes, w.scales, self.bd.sel, gt, mid, y_rm) + [RBK] + acc(cnt_dev)
        dfs = [("PFX3_D", str(D3)), ("PFG_NC", str(self.nc)), ("PFG_NOWN", "1"), ("PFG_WD_NUM", str(self.wd))]
        if bfp8_a:
            dfs.append(("PFG_BFP8_A", "1"))
        cdefs = []
        if self.fid == "HiFi2":
            cdefs.append(("PFG_HIFI2", "1"))
        elif self.fid == "LoFi":
            cdefs.append(("PFG_LOFI", "1"))
        cb_key = ("dn_rm", self.v5, KT, NSO, sw, cmax, rowb, bfp8_a)
        cbs = self._cb_cache.get(cb_key)
        if cbs is None:
            B16 = ttnn.bfloat16
            a_dt, a_pg = (ttnn.bfloat8_b, 1088) if bfp8_a else (B16, 2048)
            cnt_bytes = (E + 32) * 4
            cbs = [
                self._mk_cb(0, RBK * BT, ttnn.bfloat4_b, 512),
                self._mk_cb(1, 2 * sw * NSO, ttnn.DataType.FP8_E4M3, 1024),
                self._mk_cb(2, 2 * cmax * KT, a_dt, a_pg),
                self._mk_cb(3, 4 if self.v5 else 2, ttnn.float32, 4096),
                self._mk_cb(7, 16, B16, 2048),
                self._mk_cb(16, cmax * sw, B16, 2048),
                self._mk_cb(25, NSO, B16, 2048),
                self._mk_cb(26, KT, B16, 2048),
                self._mk_cb(27, 16 if self.v5 else 4, B16, 2048),
                self._mk_cb(28, cmax * sw, B16, 2048),
                self._mk_cb(5, 1, ttnn.uint32, rowb),
                self._mk_cb(6, 1, ttnn.uint32, rowb),
                self._mk_cb(8, 1, ttnn.uint32, rowb),
                self._mk_cb(9, 1, ttnn.uint32, cnt_bytes),
                self._mk_cb(10, 1, ttnn.uint32, cnt_bytes),
            ]
            self._cb_cache[cb_key] = cbs
        kd = lambda src, cta, rt, cr, cfg, d_: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=cta, runtime_args=rt, common_runtime_args=cr, config=cfg, defines=d_,
        )
        if self.v5:
            dm_ks = self._dual_lr("pfg_dn_rm_v5_dm.cpp", [0] + ct, [1] + ct, crta, dfs)
            cp_k = kd("pfg_dn_rm_v5_compute.cpp", [KT, NT, sw, cmax], [], [], self._cc_pfg, cdefs)
            pd = ttnn.ProgramDescriptor(kernels=dm_ks + [cp_k], semaphores=[], cbs=cbs)
        else:
            pd = ttnn.ProgramDescriptor(
                kernels=[
                    kd("pfg_dn_rm_dm.cpp", [0] + ct, self._core_id_rta, crta, self._rcfg, dfs),
                    kd("pfg_dn_rm_dm.cpp", [1] + ct, self._core_id_rta, crta, self._wcfg, dfs),
                    kd("pfg_dn_rm_compute.cpp", [KT, NT, sw, cmax], [], [], self._cc_pfg, cdefs),
                ],
                semaphores=[],
                cbs=cbs,
            )
        ttnn.generic_op([w.codes, w.scales, self.bd.sel, gt, mid, y_rm, cnt_dev], pd)
        return y_rm

    def _run_topk_pack(self, ix, vals, C):
        MT = C // 32
        tpp = 4 if MT % 4 == 0 else 1
        npages = MT // tpp
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([npages, tpp * 32 * K]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        pk = (C, tpp)
        plan = self._tp_plan.get(pk)
        if plan is None:
            nc = min(npages, self.nc)
            g = self.mesh.compute_with_storage_grid_size()
            crs = ttnn.num_cores_to_corerangeset(nc, g, True)
            cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
            base, rem = divmod(npages, nc)
            rta = ttnn.RuntimeArgs()
            cur = 0
            for i, c in enumerate(cores):
                cnt = base + (1 if i < rem else 0)
                rta[c.x][c.y] = [cur, cur + cnt]
                cur += cnt
            page_b = tpp * 32 * K * 4
            cbs = [
                ttnn.CBDescriptor(total_size=tpp * 2048, core_ranges=crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint16, 2048)]),
                ttnn.CBDescriptor(total_size=tpp * 2048, core_ranges=crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.bfloat16, 2048)]),
                ttnn.CBDescriptor(total_size=page_b, core_ranges=crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.uint32, page_b)]),
            ]
            plan = (crs, rta, cbs)
            self._tp_plan[pk] = plan
        crs, rta, cbs = plan
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct = [tpp] + acc(ix, vals, out)
        crta = [ix.buffer_address(), vals.buffer_address(), out.buffer_address()]
        kd = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/topk_pack_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=ct,
            runtime_args=rta,
            common_runtime_args=crta,
            config=self._rcfg,
        )
        ttnn.generic_op([ix, vals, out], ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs))
        return out

    def _run_pfg(self, xs, w, gt, cnt_dev, nslot, act, C):
        key = "gu" if act else "dn"
        a_bfp8 = (xs.dtype == ttnn.bfloat8_b)
        o_bfp8 = bool(act and self.bfp8a)
        default_cm = int(os.environ.get("PFL_PFG_CMAX_GU", "15" if a_bfp8 else ("4" if C <= 2048 else "8"))) if act else int(
            os.environ.get("PFL_PFG_CMAX_DN", "15" if a_bfp8 else "12")
        )
        while True:
            cmax = self._cm.get(key, default_cm)
            try:
                return self._launch_pfg(xs, w, gt, cnt_dev, nslot, act, cmax, a_bfp8, o_bfp8)
            except RuntimeError as e:
                msg = str(e)
                if ("clash" not in msg and "Out of Memory" not in msg) or cmax <= 1:
                    raise
                self._cm[key] = max(1, cmax // 2)
                print(f"[PFL_MOE_FAST] PfgMM {key}: cmax {cmax} -> {self._cm[key]} (L1 clash fallback)", flush=True)

    def _launch_pfg(self, xs, w, gt, cnt_dev, nslot, act, cmax, a_bfp8=False, o_bfp8=False):
        K_, N_ = w.K, w.N
        KT, NT = K_ // 32, N_ // 32
        NP = NT // 2 if act else NT
        BT = self.bd.bt
        NSO = (KT + 15) // 16
        NCOL = 2 if act else 1
        o_dt = ttnn.bfloat8_b if o_bfp8 else ttnn.bfloat16
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, nslot, 32, NP * 32]), o_dt, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        RW = 512 if nslot <= 2500 else 768
        rowb = RW * 4
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        xa, oa = xs.buffer_address(), out.buffer_address()
        crta = [
            w.codes.buffer_address(),
            w.scales.buffer_address(),
            self.bd.sel.buffer_address(),
            gt.buffer_address(),
            xa,
            oa,
            cnt_dev.buffer_address(),
            rowb,
            0,      # slot 8 unused when PFG_COMMON_RTA (me is per-core RTA 0)
            xa,
            xa,
            oa,
            0,
            0,
        ]
        D3 = 4
        RBK = 2 * D3
        ct = (
            [KT, NT, BT, w.spg, w.goff, int(act), cmax]
            + acc(w.codes, w.scales, self.bd.sel, gt, xs, out)
            + [RBK]
            + acc(cnt_dev, xs, xs, out)
        )
        dfs = [
            ("PFX3_D", str(D3)),
            ("PFG_Q4", "1"),
            ("PFG_SELF", "1"),
            ("PFG_COMMON_RTA", "1"),
            ("PFG_NC", str(self.nc)),
            ("PFG_NOWN", "1"),
            ("PFG_WD_NUM", str(self.wd)),
        ]
        if a_bfp8:
            dfs.append(("PFG_BFP8_A", "1"))
        if o_bfp8:
            dfs.append(("PFG_BFP8_OUT", "1"))
        cdefs = [("PFG_Q4", "1"), ("PFG_DEC4", "1"), ("PFG_INSILU", "1"), ("PFG_PAIR", "1")]
        if self.fid == "HiFi2":
            cdefs.append(("PFG_HIFI2", "1"))
        elif self.fid == "LoFi":
            cdefs.append(("PFG_LOFI", "1"))
        kd = lambda src, cta, rt, cr, cfg, d_: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=cta,
            runtime_args=rt,
            common_runtime_args=cr,
            config=cfg,
            defines=d_,
        )
        pd = ttnn.ProgramDescriptor(
            kernels=[
                kd("pfg_dm.cpp", [0] + ct, self._core_id_rta, crta, self._rcfg, dfs),
                kd("pfg_dm.cpp", [1] + ct, self._core_id_rta, crta, self._wcfg, dfs),
                kd("pfg_compute.cpp", [KT, NT, int(act), cmax, 0, 0], [], [], self._cc_pfg, cdefs),
            ],
            semaphores=[],
            cbs=self._pfg_cbs(KT, NCOL, NSO, cmax, rowb, a_bfp8, o_bfp8),
        )
        ttnn.generic_op([w.codes, w.scales, self.bd.sel, gt, xs, out, cnt_dev], pd)
        return out


    def _native_dtypes(self):
        if self.native_mode == "bf4_bf4":
            return ttnn.bfloat4_b, ttnn.bfloat4_b
        if self.native_mode == "bf8_bf8":
            return ttnn.bfloat8_b, ttnn.bfloat8_b
        return ttnn.bfloat4_b, ttnn.bfloat8_b

    def _convert_bs2bf(self, w, gt, act, dt_out):
        KT, NT = w.K // 32, w.N // 32
        BT = self.bd.bt
        NSO = (KT + 15) // 16
        NCOL = 2 if act else 1
        is_bf4 = (dt_out == ttnn.bfloat4_b)
        wtb, pt = (576, 8) if is_bf4 else (1088, 4)
        e_loc = E // self.ep_n
        nj_per_e = (NT // 2) if act else NT
        out_tiles = NCOL * KT
        npages = out_tiles // pt
        n_tot_pages = e_loc * nj_per_e * npages
        page_bytes = pt * wtb
        dst = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, n_tot_pages, page_bytes]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cxy = self._cxy_dev
        ct = [KT, NT, BT, w.spg, w.goff, int(act), wtb, pt, self.nc, self.ep_n] + acc(w.codes, w.scales, self.bd.sel, gt, cxy, dst)
        crta = [w.codes.buffer_address(), w.scales.buffer_address(), self.bd.sel.buffer_address(), gt.buffer_address(), cxy.buffer_address(), dst.buffer_address()]
        nb = KT // BT
        batch = 4 if nb >= 4 else nb
        rbk = 2 * batch
        B16 = ttnn.bfloat16
        cb_out_dt, cb_out_pg = (B16, 2048) if is_bf4 else (dt_out, wtb)
        cbs = [
            self._mk_cb(0, rbk * BT, ttnn.bfloat4_b, 512),
            self._mk_cb(1, 2 * NCOL * NSO, ttnn.DataType.FP8_E4M3, 1024),
            self._mk_cb(3, 2, ttnn.float32, 4096),
            self._mk_cb(7, 16, B16, 2048),
            self._mk_cb(9, 1, ttnn.uint32, 512),
            self._mk_cb(10, 1, ttnn.uint32, 512),
            self._mk_cb(16, 2 * out_tiles, cb_out_dt, cb_out_pg),
            self._mk_cb(25, NSO, B16, 2048),
            self._mk_cb(27, 8, B16, 2048),
        ]
        dfs = [("BS2BF_RN4", "1")] if is_bf4 else []
        if is_bf4:
            cbs.append(self._mk_cb(17, 2, ttnn.uint8, page_bytes))
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False, bfp8_pack_precise=True
        )
        dm0 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
        dm1 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)
        mk = lambda src, cta, cfg: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=cta, runtime_args=self._core_id_rta, common_runtime_args=crta, config=cfg, defines=dfs,
        )
        cp = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/bs2bf_compute.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=[KT, NT, int(act), self.nc, self.ep_n],
            runtime_args=self._core_id_rta, common_runtime_args=[], config=cc,
        )
        ttnn.generic_op(
            [w.codes, w.scales, self.bd.sel, gt, cxy, dst],
            ttnn.ProgramDescriptor(kernels=[mk("bs2bf_dm.cpp", [0] + ct, dm0), mk("bs2bf_dm.cpp", [1] + ct, dm1), cp], semaphores=[], cbs=cbs),
        )
        return dst

    def _repack_tile_to_pages(self, src_tile, wtb, pt, n_pages):
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        dst = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, n_pages, pt * wtb]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        cb = ttnn.CBDescriptor(
            total_size=pt * wtb, core_ranges=self.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint8, page_size=pt * wtb)],
        )
        kd = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/repack_pages_dm.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=[wtb, pt, self.nc] + acc(src_tile, dst),
            runtime_args=self._core_id_rta, common_runtime_args=[src_tile.buffer_address(), dst.buffer_address(), n_pages],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        ttnn.generic_op([src_tile, dst], ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[cb]))
        return dst

    def _convert_hf2bf(self, L, dt_gu, dt_dn):
        from flash_card import PFX, hf
        p = f"{PFX}layers.{L}.mlp.experts."
        nd = self.mesh.get_num_devices()
        e_loc = E // self.ep_n
        wtb_gu, pt_gu = (576, 8) if dt_gu == ttnn.bfloat4_b else (1088, 4)
        wtb_dn, pt_dn = (576, 8) if dt_dn == ttnn.bfloat4_b else (1088, 4)
        keys = [f"{p}{e}.{nm}.weight" for e in range(E) for nm in ("gate_proj", "up_proj", "down_proj")]
        sd = hf(keys)
        gu_all = torch.stack([torch.cat([sd[f"{p}{e}.gate_proj.weight"], sd[f"{p}{e}.up_proj.weight"]], dim=0) for e in range(E)], dim=0).to(torch.bfloat16)
        dn_all = torch.stack([sd[f"{p}{e}.down_proj.weight"] for e in range(E)], dim=0).to(torch.bfloat16)
        del sd
        if self.ep_n > 1 and nd >= self.ep_n:
            gu_shards, dn_shards = [], []
            for card in range(nd):
                idx = list(range(card % self.ep_n, E, self.ep_n))
                gu_shards.append(gu_all[idx].reshape(e_loc, 2, 16, 32, 64, 32).permute(0, 2, 3, 4, 1, 5).contiguous().reshape(1, 1, e_loc * 16 * 32, 128 * 32))
                dn_shards.append(dn_all[idx].contiguous().reshape(1, 1, e_loc * 64 * 32, 16 * 32))
            t_gu = ttnn.from_torch(torch.cat(gu_shards, dim=0), dtype=dt_gu, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
            t_dn = ttnn.from_torch(torch.cat(dn_shards, dim=0), dtype=dt_dn, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        else:
            card = self.ep_card
            idx = list(range(card, E, self.ep_n))
            gup = gu_all[idx].reshape(e_loc, 2, 16, 32, 64, 32).permute(0, 2, 3, 4, 1, 5).contiguous().reshape(1, 1, e_loc * 16 * 32, 128 * 32)
            dnp = dn_all[idx].contiguous().reshape(1, 1, e_loc * 64 * 32, 16 * 32)
            t_gu = ttnn.from_torch(gup, dtype=dt_gu, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            t_dn = ttnn.from_torch(dnp, dtype=dt_dn, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        del gu_all, dn_all
        w_gu = self._repack_tile_to_pages(t_gu, wtb_gu, pt_gu, e_loc * 16 * (128 // pt_gu))
        w_dn = self._repack_tile_to_pages(t_dn, wtb_dn, pt_dn, e_loc * 64 * (16 // pt_dn))
        ttnn.deallocate(t_gu)
        ttnn.deallocate(t_dn)
        return w_gu, w_dn

    def _get_native_weights(self, L):
        pair = self._native_w.get(L)
        if pair is None:
            pool = self.m.pools[L]
            if hasattr(pool, "native_w"):
                self._native_w[L] = pool.native_w
                return pool.native_w
            dt_gu, dt_dn = self._native_dtypes()
            def _drop_w(w):
                for attr in ("codes", "scales"):
                    t = getattr(w, attr, None)
                    if t is not None:
                        ttnn.deallocate(t)
                        setattr(w, attr, None)
            if self.native_src == "hf":
                w_gu, w_dn = self._convert_hf2bf(L, dt_gu, dt_dn)
                if self.native_drop_bs:
                    _drop_w(pool.gu)
                    _drop_w(pool.dn)
            else:
                w_gu = self._convert_bs2bf(pool.gu, self._gtable(L, "gu"), 1, dt_gu)
                if self.native_drop_bs:
                    _drop_w(pool.gu)
                w_dn = self._convert_bs2bf(pool.dn, self._gtable(L, "dn"), 0, dt_dn)
                if self.native_drop_bs:
                    _drop_w(pool.dn)
            pair = (w_gu, w_dn)
            self._native_w[L] = pair
        return pair

    def preconvert_native(self, layers=None):
        """Optional load-time conversion of all MoE layers from BsPool -> packed native BF4/BF8."""
        if not self.native_bf4:
            return
        ls = list(layers) if layers is not None else list(range(len(self.m.pools)))
        if self.native_drop_bs:
            ls = list(reversed(ls))
        for L in ls:
            self._get_native_weights(L)
        ttnn.synchronize_device(self.mesh)

    def _run_pfg_gu_native(self, x_rm, gidx_dev, w_gu, w_meta, cnt_dev, nslot, C):
        KT, NT = w_meta.K // 32, w_meta.N // 32
        NP = NT // 2
        _gu_pgb = int(w_gu.shape[-1])
        if _gu_pgb == 4608:
            dt_gu, wtb_gu, pt_gu = ttnn.bfloat4_b, 576, 8
        elif _gu_pgb == 4352:
            dt_gu, wtb_gu, pt_gu = ttnn.bfloat8_b, 1088, 4
        elif _gu_pgb == 2304:
            dt_gu, wtb_gu, pt_gu = ttnn.bfloat4_b, 576, 4
        else:
            dt_gu, _ = self._native_dtypes()
            wtb_gu, pt_gu = (576, 8) if dt_gu == ttnn.bfloat4_b else (1088, 4)
        dec_fast = self.decode_fast and (C <= 512)
        gu_fast = self.gu_fast or dec_fast
        eff_fid = os.environ.get("PFL_PFG_DECODE_FID", "LoFi") if dec_fast else self.fid
        gt_env = os.environ.get("PFL_GU_NAT_GTBLK", "")
        if gt_env:
            gt_blk = int(gt_env)
        elif dec_fast and dt_gu == ttnn.bfloat4_b and KT == 80:
            gt_blk = 80
        else:
            gt_pref = 64 if dt_gu == ttnn.bfloat4_b else 32
            gt_blk = gt_pref if KT % gt_pref == 0 else max(d for d in (40, 32, 20, 16, 8) if KT % d == 0)
        if dec_fast:
            cmax = int(os.environ.get("PFL_GU_DEC_CMAX", "4"))
        else:
            cmax = int(os.environ.get("PFL_GU_NAT_CMAX", "12" if KT <= 64 else "8"))
        pg_env = os.environ.get("PFL_GU_NAT_PG", "")
        pg_dec_env = os.environ.get("PFL_GU_DEC_PG", "") if C <= 512 else ""
        if pg_env:
            pg_hot, pg_mid, pg_tail, hot_c, tail_n = [int(v) for v in pg_env.split(",")]
        elif pg_dec_env:
            _pgv = int(pg_dec_env)
            pg_hot, pg_mid, pg_tail, hot_c, tail_n = (_pgv, _pgv, _pgv, 4, 0)
        elif self.gu_np5_fix and dec_fast and NP in (4, 5):
            pg_hot, pg_mid, pg_tail, hot_c, tail_n = (NP, NP, NP, 4, 0)
        elif dec_fast and NP == 4:
            pg_hot, pg_mid, pg_tail, hot_c, tail_n = (4, 4, 2, 4, 80)
        else:
            pg_hot, pg_mid, pg_tail, hot_c, tail_n = (8, 8, 4, 10, 28) if C <= 2048 else (8, 16, 4, 12, 28)
        pg_hot, pg_mid, pg_tail = min(pg_hot, NP), min(pg_mid, NP), min(pg_tail, NP)
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, nslot, 32, NP * 32]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        dfs = [("PFG_NC", str(self.nc)), ("PFG_EP_N", str(self.ep_n)), ("PFG_E", str(E)), ("PFG_BFP8_OUT", "1")]
        if gu_fast:
            dfs.append(("PFG_GU_FAST", "1"))
        if eff_fid == "HiFi2":
            dfs.append(("PFG_HIFI2", "1"))
        tbl_bytes = 36864 if (gu_fast or pg_dec_env) else 16384
        cb_key = ("gu_nat", dt_gu, KT, gt_blk, cmax, tbl_bytes)
        cbs = self._cb_cache.get(cb_key)
        if cbs is None:
            cbs = [
                self._mk_cb(0, 2 * 2 * KT, dt_gu, wtb_gu),
                self._mk_cb(2, cmax * KT, ttnn.bfloat8_b, 1088),
                self._mk_cb(5, 4, ttnn.uint32, 16),
                self._mk_cb(7, 4, ttnn.uint32, 16),
                self._mk_cb(6, 1, ttnn.uint32, tbl_bytes),
                self._mk_cb(9, 1, ttnn.uint32, (E + 32) * 4),
                self._mk_cb(16, 2 * cmax, ttnn.bfloat8_b, 1088),
                self._mk_cb(29, 2 * gt_blk, ttnn.bfloat16, 2048),
                self._mk_cb(30, cmax, ttnn.uint32, 128),
            ]
            self._cb_cache[cb_key] = cbs
        ct = [KT, NT, wtb_gu, pt_gu, gt_blk, cmax, pg_hot, pg_mid, pg_tail, hot_c, tail_n] + acc(w_gu, x_rm, out, cnt_dev, gidx_dev)
        crta = [w_gu.buffer_address(), x_rm.buffer_address(), out.buffer_address(), cnt_dev.buffer_address(), gidx_dev.buffer_address(), self._c0_wc.x, self._c0_wc.y]
        dm_ks = self._dual_quad("pfg_gu_bf_ws2_dm.cpp", [0] + ct, [1] + ct, crta, dfs)
        cc_gu = self._cc_bf_approx if os.environ.get("PFL_MOE_APPROX", "0") == "1" else self._cc_bf
        cp_k = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/pfg_gu_bf_ws2_compute.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=[KT, NT, gt_blk, cmax],
            runtime_args=[], common_runtime_args=[], config=cc_gu, defines=dfs,
        )
        ttnn.generic_op([w_gu, x_rm, out, cnt_dev, gidx_dev], ttnn.ProgramDescriptor(kernels=dm_ks + [cp_k], semaphores=self._ws_sem0, cbs=cbs))
        return out

    def _run_pfg_dn_native(self, mid, w_dn, w_meta, cnt_dev, nslot, C):
        KT, NT = w_meta.K // 32, w_meta.N // 32
        _dn_pgb = int(w_dn.shape[-1])
        if _dn_pgb == 4352:
            dt_dn, wtb_dn, pt_dn = ttnn.bfloat8_b, 1088, 4
        elif _dn_pgb == 4608:
            dt_dn, wtb_dn, pt_dn = ttnn.bfloat4_b, 576, 8
        elif _dn_pgb == 2304:
            dt_dn, wtb_dn, pt_dn = ttnn.bfloat4_b, 576, 4
        elif _dn_pgb == 2880:
            dt_dn, wtb_dn, pt_dn = ttnn.bfloat4_b, 576, 5
        elif _dn_pgb == 5440:
            dt_dn, wtb_dn, pt_dn = ttnn.bfloat8_b, 1088, 5
        else:
            _, dt_dn = self._native_dtypes()
            wtb_dn, pt_dn = (576, min(8, KT)) if dt_dn == ttnn.bfloat4_b else (1088, 4)
        dec_fast = self.decode_fast and (C <= 512)
        pipe_w = self.dn_pipe_w or dec_fast
        eff_fid = os.environ.get("PFL_PFG_DECODE_FID", "LoFi") if dec_fast else self.fid
        if dec_fast:
            sw = int(os.environ.get("PFL_DN_DEC_SW", "16" if (NT % 16 == 0) else "8"))
            cmax = int(os.environ.get("PFL_DN_DEC_CMAX", "4"))
        else:
            sw = int(os.environ.get("PFL_DN_NAT_SW", "8"))
            cmax = int(os.environ.get("PFL_DN_NAT_CMAX", "14"))
        wd_n = os.environ.get("PFL_DN_NAT_WD", "2")
        use_topo = os.environ.get("PFL_DN_NAT_TOPO", "1") == "1"
        pb = 0
        if pipe_w:
            pb_env = os.environ.get("PFL_DN_PIPE_PB", "")
            if pb_env:
                pb = int(pb_env)
            else:
                pb = next((d for d in (8, 4, 2, 1) if sw % d == 0 and 2 * d * KT * wtb_dn <= 98304), 1)
            assert sw % pb == 0 and pb >= 1, f"PFL_DN_PIPE_PB={pb} must divide sw={sw}"
        y_rm = ttnn.allocate_tensor_on_device(
            ttnn.Shape([nslot * 32, w_meta.N]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        RW = 256 if nslot <= 2500 else 384
        rowb = RW * 4
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        dfs = [("PFG_NC", str(self.nc)), ("PFG_EP_N", str(self.ep_n)), ("PFG_E", str(E)), ("PFG_BFP8_A", "1"), ("PFG_WD_NUM", wd_n)]
        if use_topo:
            dfs.append(("PFG_TOPO_RTA", "1"))
        if eff_fid == "HiFi2":
            dfs.append(("PFG_HIFI2", "1"))
        if pb > 0:
            dfs.append(("PFG_DN_PIPE_W", str(pb)))
        if self.dn_valid_wr:
            dfs.append(("PFG_DN_VALID_WR", "1"))
        cb_w_tiles = (2 * pb * KT) if pb > 0 else (4 * KT)
        cb_key = ("dn_nat", dt_dn, pt_dn, KT, sw, cmax, rowb, pb)
        cbs = self._cb_cache.get(cb_key)
        if cbs is None:
            cnt_bytes = (E + 32) * 4
            cbs = [
                self._mk_cb(0, cb_w_tiles, dt_dn, wtb_dn),
                self._mk_cb(2, 2 * cmax * KT, ttnn.bfloat8_b, 1088),
                self._mk_cb(5, 1, ttnn.uint32, rowb),
                self._mk_cb(6, 1, ttnn.uint32, rowb),
                self._mk_cb(8, 1, ttnn.uint32, rowb),
                self._mk_cb(9, 1, ttnn.uint32, cnt_bytes),
                self._mk_cb(10, 1, ttnn.uint32, cnt_bytes),
                self._mk_cb(16, cmax * sw, ttnn.bfloat16, 2048),
                self._mk_cb(28, cmax * sw, ttnn.bfloat16, 2048),
            ]
            self._cb_cache[cb_key] = cbs
        ct = [KT, NT, wtb_dn, pt_dn, sw, cmax] + acc(w_dn, mid, y_rm, cnt_dev)
        crta = [w_dn.buffer_address(), mid.buffer_address(), y_rm.buffer_address(), cnt_dev.buffer_address(), rowb]
        if use_topo:
            dkd_dn, _ = self._topo_dn
            dm_ks = dkd_dn("pfg_dn_bf_pk_dm.cpp", [0] + ct, [1] + ct, crta, dfs)
        else:
            dm_ks = self._dual_lr("pfg_dn_bf_pk_dm.cpp", [0] + ct, [1] + ct, crta, dfs)
        cp_k = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/pfg_dn_bf_pk_compute.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=[KT, NT, sw, cmax],
            runtime_args=[], common_runtime_args=[], config=self._cc_bf, defines=dfs,
        )
        ttnn.generic_op([w_dn, mid, y_rm, cnt_dev], ttnn.ProgramDescriptor(kernels=dm_ks + [cp_k], semaphores=[], cbs=cbs))
        return y_rm

    def _get_all_mcast_rects(self):
        """Harvesting-safe physically contiguous rectangles covering all NC cores except Core (0,0)."""
        if self._all_mcast_rects is not None:
            return self._all_mcast_rects
        g = self.mesh.compute_with_storage_grid_size()
        gx, gy = g.x, g.y

        def phys(lx, ly):
            wc = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))
            return wc.x, wc.y

        c0_px, c0_py = phys(0, 0)
        y_runs = []
        for ly in range(gy):
            py = phys(0, ly)[1]
            assert all(phys(lx, ly)[1] == py for lx in range(gx)), f"Non-row-aligned grid at ly={ly}"
            if y_runs and py == y_runs[-1][1] + 1:
                y_runs[-1][1] = py
            else:
                y_runs.append([py, py])
        x_runs = []
        for lx in range(gx):
            px = phys(lx, 0)[0]
            assert all(phys(lx, ly)[0] == px for ly in range(gy)), f"Non-col-aligned grid at lx={lx}"
            if x_runs and px == x_runs[-1][1] + 1:
                x_runs[-1][1] = px
            else:
                x_runs.append([px, px])
        rects = []
        for ya, yb in y_runs:
            for xa, xb in x_runs:
                cnt = (xb - xa + 1) * (yb - ya + 1)
                if xa <= c0_px <= xb and ya <= c0_py <= yb:
                    cnt -= 1
                if cnt > 0:
                    rects.append((xa, ya, xb, yb, cnt))
        assert 1 <= len(rects) <= 4 and sum(r[4] for r in rects) == self.nc - 1, (
            f"Unexpected Blackhole mcast grid rects={rects}, nc={self.nc}"
        )
        self._all_mcast_rects = rects
        return rects

    def _run_rt17_croute(self, L, xm, valid, C, l1_out=False, compact_y=False):
        """Opt-in PFL_RT17_CROUTE=1 (R2-1b): single-program 80-core Router17 + CRoute planner (MT=4/8)."""
        from rt17_croute import Router17CRoute, pack_router_weight_device
        w_pk = self._rt17_cr_w.get(L)
        if w_pk is None:
            w_pk = pack_router_weight_device(self.m.layers[L]["router"], self.mesh, H=H, E=E)
            self._rt17_cr_w[L] = w_pk
        runner = self._rt17_cr_runners.get(C)
        if runner is None:
            runner = Router17CRoute(self.mesh, M=C, K=K, H=H, E=E)
            self._rt17_cr_runners[C] = runner
        return runner(xm, w_pk, valid=valid, l1_out=l1_out, compact_y=compact_y)

    def _run_pfg_gudn_ws(
        self, x_in, gidx_dev, w_gu, w_dn, gu_meta, dn_meta, cnt_dev, nslot, C,
        y_mc=None, compact_y=False, fuse_urm=False, two_noc_w=False,
    ):
        """Opt-in PFL_PFG_GUDN_FUSE=1: Fused 1-kernel 110-core work-stealing GU+DN (mid stays 100% in L1!).
        Supports R2-1a compact L1 y_rm (compact_y=True, y_mc=L1), R2-1d fused Phase-0 URM (fuse_urm=True),
        and R3-1a 2-NOC Dual-RISC weight streaming (two_noc_w=True)."""
        KT_GU, NT_GU = gu_meta.K // 32, gu_meta.N // 32
        NP = NT_GU // 2
        KT_DN, NT_DN = dn_meta.K // 32, dn_meta.N // 32
        assert KT_DN == NP, f"pfg_gudn_ws expects KT_DN={KT_DN} == NP={NP}"

        _gu_pgb = int(w_gu.shape[-1])
        if _gu_pgb == 4608:
            dt_gu, wtb_gu, pt_gu = ttnn.bfloat4_b, 576, 8
        elif _gu_pgb == 4352:
            dt_gu, wtb_gu, pt_gu = ttnn.bfloat8_b, 1088, 4
        elif _gu_pgb == 2304:
            dt_gu, wtb_gu, pt_gu = ttnn.bfloat4_b, 576, 4
        else:
            dt_gu, _ = self._native_dtypes()
            wtb_gu, pt_gu = (576, 8) if dt_gu == ttnn.bfloat4_b else (1088, 4)

        _dn_pgb = int(w_dn.shape[-1])
        if _dn_pgb == 2880:
            dt_dn, wtb_dn, pt_dn = ttnn.bfloat4_b, 576, 5
        elif _dn_pgb == 2304:
            dt_dn, wtb_dn, pt_dn = ttnn.bfloat4_b, 576, 4
        elif _dn_pgb == 4608:
            dt_dn, wtb_dn, pt_dn = ttnn.bfloat4_b, 576, 8
        elif _dn_pgb == 4352:
            dt_dn, wtb_dn, pt_dn = ttnn.bfloat8_b, 1088, 4
        elif _dn_pgb == 5440:
            dt_dn, wtb_dn, pt_dn = ttnn.bfloat8_b, 1088, 5
        else:
            _, dt_dn = self._native_dtypes()
            wtb_dn, pt_dn = (576, min(8, KT_DN)) if dt_dn == ttnn.bfloat4_b else (1088, 4)

        dec_fast = self.decode_fast and (C <= 512)
        eff_fid = os.environ.get("PFL_PFG_DECODE_FID", "LoFi") if dec_fast else self.fid
        sw = int(os.environ.get("PFL_GUDN_SW", "16" if (NT_DN % 16 == 0) else "8"))
        cmax_dec_s = os.environ.get("PFL_GUDN_CMAX_DEC", "").strip().lower()
        if dec_fast and cmax_dec_s and cmax_dec_s != "0":
            cmax = (4 if C >= 256 else 2) if cmax_dec_s == "auto" else int(cmax_dec_s)
        else:
            cmax = int(os.environ.get("PFL_GUDN_CMAX", "2"))
        assert 1 <= cmax <= 4, f"pfg_gudn_ws cmax={cmax} must be in 1..4"

        use_2noc = bool(two_noc_w)
        pb_env = os.environ.get("PFL_GUDN_PB", "")
        if pb_env:
            pb = int(pb_env)
        elif use_2noc:
            pb = next((d for d in (16, 8, 4, 2) if sw % d == 0 and (sw // d) <= 2 and 2 * (d // 2) * KT_DN * wtb_dn <= 65536), 0)
            if pb == 0:
                use_2noc = False
        if not use_2noc and not pb_env:
            pb = next((d for d in (8, 4, 2, 1) if sw % d == 0 and 2 * d * KT_DN * wtb_dn <= 65536), 1)
        assert sw % pb == 0 and pb >= 1, f"PFL_GUDN_PB={pb} must divide sw={sw}"

        ks_env = os.environ.get("PFL_GUDN_KSTEP", "")
        if ks_env:
            k_step = int(ks_env)
        elif use_2noc:
            k_step = next((d for d in (40, 32, 16, 8) if KT_GU % d == 0 and (d % 2 == 0) and (d % pt_gu == 0)), 0)
            if k_step == 0:
                use_2noc = False
        if not use_2noc and not ks_env:
            k_step = 16 if (KT_GU % 16 == 0 and (2 * 16) % pt_gu == 0) else 8
        assert KT_GU % k_step == 0 and (2 * k_step) % pt_gu == 0, f"Invalid k_step={k_step} for KT_GU={KT_GU}, pt_gu={pt_gu}"
        if use_2noc:
            assert (pb % 2 == 0) and (sw // pb <= 2) and (k_step % 2 == 0) and (k_step % pt_gu == 0), (
                f"PFG_2NOC_W invalid geometry: sw={sw}, pb={pb}, k_step={k_step}, pt_gu={pt_gu}"
            )
        mid_bf8 = os.environ.get("PFL_GUDN_MID_BF8", "0") == "1"
        mid_dt, mid_pg = (ttnn.bfloat8_b, 1088) if mid_bf8 else (ttnn.bfloat16, 2048)

        y_rows = (C * K) if compact_y else (nslot * 32)
        mc_y = ttnn.DRAM_MEMORY_CONFIG if y_mc is None else y_mc
        y_rm = ttnn.allocate_tensor_on_device(
            ttnn.Shape([y_rows, dn_meta.N]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc_y
        )
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        dfs = [("PFG_NC", str(self.nc)), ("PFG_EP_N", str(self.ep_n)), ("PFG_E", str(E))]
        cdfs = list(dfs)
        if eff_fid == "HiFi2":
            dfs.append(("PFG_HIFI2", "1"))
            cdfs.append(("PFG_HIFI2", "1"))
        if compact_y:
            dfs.append(("PFG_COMPACT_Y", "1"))
        if use_2noc:
            dfs.append(("PFG_2NOC_W", "1"))
            cdfs.append(("PFG_2NOC_W", "1"))
        urm_in_bf8 = bool(fuse_urm and x_in.dtype == ttnn.bfloat8_b)
        max_toks_core = ((C + self.nc - 1) // self.nc) if fuse_urm else 0
        if fuse_urm:
            dfs.append(("PFG_FUSE_URM", "1"))
            cdfs.append(("PFG_FUSE_URM", "1"))
            if urm_in_bf8:
                dfs.append(("URM_IN_BF8", "1"))

        tbl_bytes = 16384
        cb_key = ("gudn_ws", dt_gu, dt_dn, KT_GU, NP, sw, pb, k_step, cmax, mid_bf8, tbl_bytes, bool(fuse_urm), urm_in_bf8, max_toks_core, use_2noc)
        cbs = self._cb_cache.get(cb_key)
        if cbs is None:
            wgu_tiles_cb = (2 * k_step) if use_2noc else (2 * 2 * k_step)
            wdn_tiles_cb = (2 * (pb // 2) * KT_DN) if use_2noc else (2 * pb * KT_DN)
            cbs = [
                self._mk_cb(0,  wgu_tiles_cb, dt_gu, wtb_gu),
                self._mk_cb(1,  wdn_tiles_cb, dt_dn, wtb_dn),
                self._mk_cb(2,  cmax * KT_GU, ttnn.bfloat8_b, 1088),
                self._mk_cb(3,  cmax * NP, mid_dt, mid_pg),
                self._mk_cb(5,  4, ttnn.uint32, 16),
                self._mk_cb(6,  1, ttnn.uint32, tbl_bytes),
                self._mk_cb(7,  4, ttnn.uint32, 16),
                self._mk_cb(9,  1, ttnn.uint32, (E + 32) * 4),
                self._mk_cb(16, 2 * sw, ttnn.bfloat16, 2048),
                self._mk_cb(28, cmax * sw, ttnn.bfloat16, 2048),
                self._mk_cb(29, KT_GU, ttnn.bfloat16, 2048),
                self._mk_cb(30, 2 * cmax, ttnn.uint32, 128),
            ]
            if use_2noc:
                cbs.extend([
                    self._mk_cb(4, wgu_tiles_cb, dt_gu, wtb_gu),
                    self._mk_cb(8, wdn_tiles_cb, dt_dn, wtb_dn),
                ])
            if fuse_urm:
                cbs.extend([
                    self._mk_cb(17, 8, ttnn.bfloat8_b if urm_in_bf8 else ttnn.bfloat16, 1088 if urm_in_bf8 else 2048),
                    self._mk_cb(18, 8, ttnn.bfloat16, 2048),
                    self._mk_cb(19, 1, ttnn.uint32, max_toks_core * KT_GU * 64),
                    self._mk_cb(20, 1, ttnn.uint32, 512),
                ])
            self._cb_cache[cb_key] = cbs

        io_ts = [w_gu, w_dn, x_in, y_rm, cnt_dev, gidx_dev]
        ct = [KT_GU, NP, NT_DN, wtb_gu, pt_gu, wtb_dn, pt_dn, sw, pb, k_step, cmax] + acc(*io_ts)
        crta = [
            w_gu.buffer_address(), w_dn.buffer_address(), x_in.buffer_address(), y_rm.buffer_address(),
            cnt_dev.buffer_address(), gidx_dev.buffer_address(), self._c0_wc.x, self._c0_wc.y,
        ]
        if fuse_urm:
            io_ts.append(self._cxy_dev)
            ct.extend(acc(self._cxy_dev))
            rects = self._get_all_mcast_rects()
            flat_r = []
            for ri in range(4):
                flat_r.extend(rects[ri] if ri < len(rects) else (0, 0, 0, 0, 0))
            crta.extend([self._cxy_dev.buffer_address(), C // 32, len(rects)] + flat_r)

        dm_ks = self._dual_quad("pfg_gudn_ws_dm.cpp", [0] + ct, [1] + ct, crta, dfs)
        cc_gd = self._cc_bf_approx if os.environ.get("PFL_MOE_APPROX", "0") == "1" else self._cc_bf
        cp_k = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/pfg_gudn_ws_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[KT_GU, NP, NT_DN, sw, pb, k_step, cmax],
            runtime_args=(self._core_id_rta if fuse_urm else []),
            common_runtime_args=([C // 32] if fuse_urm else []),
            config=cc_gd,
            defines=cdfs,
        )
        sems = self._ws_sems3 if fuse_urm else self._ws_sem0
        ttnn.generic_op(
            io_ts,
            ttnn.ProgramDescriptor(kernels=dm_ks + [cp_k], semaphores=sems, cbs=cbs),
        )
        return y_rm

    def _get_rf_w(self, L, native_dt=False):
        lay = self.m.layers[L]
        sh_f = lay["shared"].f
        rt_w = lay["router"]
        if native_dt and sh_f.dtype == rt_w.dtype:
            dt = sh_f.dtype
            key = (L, "native", dt)
        else:
            w_bf8 = os.environ.get("PFL_RF_W_BF8", "0") == "1"
            dt = ttnn.bfloat8_b if w_bf8 else ttnn.bfloat16
            key = (L, w_bf8)
        w = self._rf_w.get(key)
        if w is None:
            sh_c = sh_f if sh_f.dtype == dt else ttnn.typecast(sh_f, dt)
            rt_c = rt_w if rt_w.dtype == dt else ttnn.typecast(rt_w, dt)
            w = ttnn.concat([sh_c, rt_c], dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            if sh_c is not sh_f: ttnn.deallocate(sh_c)
            if rt_c is not rt_w: ttnn.deallocate(rt_c)
            self._rf_w[key] = w
        return w

    def _get_dec_2d_pc(self, M, K_, N_, fp32=False):
        key = (M, K_, N_, bool(fp32))
        pc = self._rf_pc_cache.get(key)
        if pc is not None:
            return pc
        g = self.mesh.compute_with_storage_grid_size()
        mt, kt, nt = M // 32, K_ // 32, N_ // 32
        gy = next((d for d in range(min(g.y, mt), 0, -1) if mt % d == 0), 1)
        gx = next((d for d in range(min(g.x, nt), 0, -1) if nt % d == 0), 0)
        if gx >= 4:
            pcm, pcn = mt // gy, nt // gx
            sw = next((d for d in (4, 3, 2, 1) if pcn % d == 0), 1)
            sh = next((d for d in (4, 2, 1) if pcm % d == 0 and d * sw <= 4), 1)
            bw = next((d for d in (16, 10, 8, 5, 4, 2, 1) if kt % d == 0 and (2 * d * (pcm + pcn) + 2 * pcm * pcn) * 2048 <= 900000), 1)
            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
                out_block_h=pcm, out_block_w=pcn,
                per_core_M=pcm, per_core_N=pcn, transpose_mcast=False, fused_activation=None,
            )
        else:
            pc = mmcfg.cfg2d(self.mesh, M, K_, N_)
        self._rf_pc_cache[key] = pc
        return pc

    def _run_rf_mm_dec(self, xm, w_rf, C, l1_out=False):
        """Opt-in PFL_ROUTE_SH_FUSE_DEC=1 (R3-1c): fused [sh_f | router] 2D-mcast matmul for M=128..512."""
        Ny_all = int(w_rf.shape[-1])
        fid_ov = os.environ.get("PFL_RF_DEC_FID", "")
        fp32_ov = os.environ.get("PFL_RF_DEC_FP32", "")
        if fid_ov or fp32_ov:
            fid_n = fid_ov if fid_ov else "HiFi2"
            fp32 = (fp32_ov == "1") if fp32_ov else False
            ck_k = ("dec", fid_n, fp32)
            ck = self._rf_ck_cache.get(ck_k)
            if ck is None:
                ck = ttnn.WormholeComputeKernelConfig(
                    math_fidelity=getattr(ttnn.MathFidelity, fid_n), math_approx_mode=False,
                    fp32_dest_acc_en=fp32, packer_l1_acc=True,
                )
                self._rf_ck_cache[ck_k] = ck
        else:
            ck = self._route_ckc_dec
            fp32 = bool(ck.fp32_dest_acc_en)
        pc = self._get_dec_2d_pc(C, H, Ny_all, fp32=fp32)
        mc_o = ttnn.L1_MEMORY_CONFIG if l1_out else ttnn.DRAM_MEMORY_CONFIG
        return ttnn.matmul(
            xm, w_rf, program_config=pc, compute_kernel_config=ck,
            memory_config=mc_o, dtype=ttnn.bfloat16,
        )

    def _sh_swiglu_dec(self, y, h, l1_out=False):
        """Run existing kernels_sh_pf/sh_swiglu_* directly into L1 or DRAM (zero edits to fl_sh_pf.py!)."""
        C_y = int(y.shape[-2])
        NY = int(y.shape[-1])
        MT_y, NT_H, NT_Y = C_y // 32, h // 32, NY // 32
        mc_a = ttnn.L1_MEMORY_CONFIG if l1_out else ttnn.DRAM_MEMORY_CONFIG
        a = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, C_y, h]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc_a
        )
        y_l1 = (y.memory_config() == ttnn.L1_MEMORY_CONFIG)
        pk = (C_y, h, NY, y_l1, bool(l1_out))
        plan = self._sh_swiglu_plan_cache.get(pk)
        if plan is None:
            tot = MT_y * NT_H
            base, rem = divmod(tot, self.nc)
            rta_rw, rta_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            cur = 0
            for i, c_coord in enumerate(self.cores):
                n = base + (1 if i < rem else 0)
                rta_rw[c_coord.x][c_coord.y] = [cur, cur + n]
                rta_c[c_coord.x][c_coord.y] = [n]
                cur += n
            cbs = [
                self._mk_cb(0, 16, ttnn.bfloat16, 2048),
                self._mk_cb(1, 16, ttnn.bfloat16, 2048),
                self._mk_cb(16, 16, ttnn.bfloat16, 2048),
            ]
            sh_kdir = os.path.join(_HERE, "kernels_sh_pf")
            ct_r = [NT_H, NT_Y] + ttnn.TensorAccessorArgs(y).get_compile_time_args()
            ct_w = ttnn.TensorAccessorArgs(a).get_compile_time_args()
            cfg_c = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                fp32_dest_acc_en=True, dst_full_sync_en=False,
            )
            kd_c = ttnn.KernelDescriptor(
                kernel_source=os.path.join(sh_kdir, "sh_swiglu_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs, compile_time_args=[], runtime_args=rta_c, config=cfg_c,
            )
            plan = (
                rta_rw, cbs, ct_r, ct_w, kd_c,
                os.path.join(sh_kdir, "sh_swiglu_reader.cpp"),
                os.path.join(sh_kdir, "sh_swiglu_writer.cpp"),
            )
            self._sh_swiglu_plan_cache[pk] = plan
        rta_rw, cbs, ct_r, ct_w, kd_c, src_r, src_w = plan
        kd_r = ttnn.KernelDescriptor(
            kernel_source=src_r, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=ct_r, runtime_args=rta_rw,
            common_runtime_args=[y.buffer_address()], config=self._rcfg,
        )
        kd_w = ttnn.KernelDescriptor(
            kernel_source=src_w, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=ct_w, runtime_args=rta_rw,
            common_runtime_args=[a.buffer_address()], config=self._wcfg,
        )
        ttnn.generic_op([y, a], ttnn.ProgramDescriptor(kernels=[kd_r, kd_c, kd_w], semaphores=[], cbs=cbs))
        return a

    def _sh_from_rf_dec(self, sh_mod, rf_out, C, l1_out=False):
        """Run shared SwiGLU + down 2D-mcast from fused [sh_f | router] rf_out (L1 intermediates when l1_out=True)."""
        import fl_sh_pf
        h = int(sh_mod.h)
        a = self._sh_swiglu_dec(rf_out, h=h, l1_out=l1_out)
        pc_d = self._get_dec_2d_pc(C, h, H, fp32=False)
        mc_o = ttnn.L1_MEMORY_CONFIG if l1_out else ttnn.DRAM_MEMORY_CONFIG
        o = ttnn.matmul(
            a, sh_mod.d, program_config=pc_d, compute_kernel_config=fl_sh_pf._sh_ck(self.mesh),
            memory_config=mc_o, dtype=ttnn.bfloat16,
        )
        ttnn.deallocate(a)
        return o, rf_out

    def _run_rf_mm(self, xm, w_rf, C):
        from fl_gdn_turbo import cfg2d_turbo
        fid_n = os.environ.get("PFL_RF_FID", "HiFi2")
        fp32 = os.environ.get("PFL_RF_FP32", "1") == "1"
        ck_k = (fid_n, fp32)
        ck = self._rf_ck_cache.get(ck_k)
        if ck is None:
            ck = ttnn.WormholeComputeKernelConfig(
                math_fidelity=getattr(ttnn.MathFidelity, fid_n), math_approx_mode=False,
                fp32_dest_acc_en=fp32, packer_l1_acc=True,
            )
            self._rf_ck_cache[ck_k] = ck
        Ny_all = int(w_rf.shape[-1])
        mbw = 16 if (w_rf.dtype == ttnn.bfloat8_b and not fp32) else 8
        pc = cfg2d_turbo(self.mesh, C, H, Ny_all, xm.dtype, ttnn.bfloat16, max_bw=mbw)
        if fp32 and pc.out_subblock_h * pc.out_subblock_w > 4:
            sh = 1
            sw = pc.per_core_N if pc.per_core_N <= 4 else max(d for d in (4, 3, 2, 1) if pc.per_core_N % d == 0)
            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=pc.compute_with_storage_grid_size,
                in0_block_w=pc.in0_block_w, out_subblock_h=sh, out_subblock_w=sw,
                per_core_M=pc.per_core_M, per_core_N=pc.per_core_N,
                transpose_mcast=pc.transpose_mcast, fused_activation=None,
            )
        return ttnn.matmul(xm, w_rf, program_config=pc, compute_kernel_config=ck,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16)

    def _all_gather_sp_pk(self, pk_sp):
        """Gather [1, 1, C_sp//8, 48] uint32 RM packed top-8 (96 KB @ C=8192) along dim=2 across 2 SP cards."""
        if self._sp_ag is not None:
            return self._sp_ag(pk_sp)
        mc = self.mc
        _def_l = str(mc._ccl_links()) if hasattr(mc, "_ccl_links") else "2"
        nlinks = int(os.environ.get("PFL_MOE_SP_AG_LINKS", os.environ.get("PFL_CCL_LINKS", _def_l)))
        topo = mc._ccl_topo() if hasattr(mc, "_ccl_topo") else ttnn.Topology.Linear
        if getattr(mc, "ccl", None) is not None:
            return ttnn.experimental.all_gather_async(
                pk_sp,
                persistent_output_buffer=None,
                dim=2,
                multi_device_global_semaphore=mc.ccl.get_and_cycle_ag_semaphore_handles(mc.tp_axis),
                num_links=nlinks,
                cluster_axis=mc.tp_axis,
                topology=topo,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                barrier_semaphore=mc.ccl.get_and_cycle_barrier_semaphore_handle(mc.tp_axis),
            )
        return ttnn.all_gather(pk_sp, dim=2, num_links=nlinks, topology=topo, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _run_croute_sp(self, xm_sp, router_w, valid, C):
        """Opt-in PFL_MOE_SP_ROUTE=1: bit-exact 2/4-card SP router_mm(C/EP) + croute_sp_top8 + AG + NG=64 croute_sp_plan."""
        C_sp = C // self.ep_n
        NOCT = C_sp // 8
        lgd_sp = self._route_mm_v5(xm_sp, router_w, C_sp)
        pk_sp = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, NOCT, 48]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct1 = [self.nc] + acc(lgd_sp, self._cxy_dev, pk_sp)
        crta1 = [lgd_sp.buffer_address(), self._cxy_dev.buffer_address(), pk_sp.buffer_address(), NOCT, C_sp, valid]
        cbs1 = self._sp_cb_cache.get("top8")
        if cbs1 is None:
            cbs1 = [
                self._mk_cb(0, 2, ttnn.bfloat16, 4096),
                self._mk_cb(1, 1, ttnn.uint32, 2048),
                self._mk_cb(2, 2, ttnn.uint32, 16),
            ]
            self._sp_cb_cache["top8"] = cbs1
        kd = lambda src, cta, crta, cfg, dfs=[]: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=cta, runtime_args=self._core_id_rta,
            common_runtime_args=crta, config=cfg, defines=dfs,
        )
        ttnn.generic_op(
            [lgd_sp, self._cxy_dev, pk_sp],
            ttnn.ProgramDescriptor(
                kernels=[
                    kd("croute_sp_top8_dm.cpp", [0] + ct1, crta1, self._wcfg),
                    kd("croute_sp_top8_dm.cpp", [1] + ct1, crta1, self._rcfg),
                ],
                semaphores=[], cbs=cbs1,
            ),
        )
        ttnn.deallocate(lgd_sp)

        pk_all = self._all_gather_sp_pk(pk_sp)
        ttnn.deallocate(pk_sp)

        MT = C // 32
        nact = min(self.nc, MT)
        max_nr = (MT + nact - 1) // nact
        nslot = (C * K) // (32 * self.ep_n) + (E // self.ep_n)
        if self.ep_n > 1:
            nslot = min(nslot + 64, (C * K) // 32 + E)
        grp_buf_u32 = min(131072, max(16384, (C * K) // self.ep_n + 4096))
        gidx_slots = nslot
        gidx_dev = ttnn.allocate_tensor_on_device(ttnn.Shape([nslot, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        back_dev = ttnn.allocate_tensor_on_device(ttnn.Shape([MT, 32 * K]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        wt_dev   = ttnn.allocate_tensor_on_device(ttnn.Shape([MT, 32 * K]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        cnt_dev  = ttnn.allocate_tensor_on_device(ttnn.Shape([1, E + 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)

        ct2 = [self.nc, max_nr, gidx_slots, grp_buf_u32] + acc(pk_all, self._cxy_dev, gidx_dev, back_dev, wt_dev, cnt_dev)
        c0 = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        crta2 = [
            pk_all.buffer_address(), self._cxy_dev.buffer_address(), gidx_dev.buffer_address(),
            back_dev.buffer_address(), wt_dev.buffer_address(), cnt_dev.buffer_address(),
            MT, valid, nact, c0.x, c0.y,
        ]
        ck2 = ("plan", max_nr, gidx_slots, grp_buf_u32)
        cbs2 = self._sp_cb_cache.get(ck2)
        if cbs2 is None:
            pk_bytes = ((max_nr * 768 + 63) // 64) * 64
            gi_bytes = (grp_buf_u32 + gidx_slots * 32) * 4
            cbs2 = [
                self._mk_cb(0, 1, ttnn.uint32, pk_bytes),
                self._mk_cb(1, 1, ttnn.uint32, 4096),
                self._mk_cb(2, 1, ttnn.uint32, max_nr * 256),
                self._mk_cb(3, 1, ttnn.uint32, 4096),
                self._mk_cb(4, 1, ttnn.uint32, max_nr * 256 * 4 + 1024),
                self._mk_cb(5, 1, ttnn.uint32, gi_bytes),
                self._mk_cb(6, 1, ttnn.uint32, 12288),
            ]
            self._sp_cb_cache[ck2] = cbs2
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(5)]
        dfs = [("CROUTE_EP_N", str(self.ep_n))]
        ttnn.generic_op(
            [pk_all, self._cxy_dev, gidx_dev, back_dev, wt_dev, cnt_dev],
            ttnn.ProgramDescriptor(kernels=[kd("croute_sp_plan_dm.cpp", ct2, crta2, self._wcfg, dfs)], semaphores=sems, cbs=cbs2),
        )
        ttnn.deallocate(pk_all)
        return gidx_dev, back_dev, wt_dev, cnt_dev, nslot

    def _route_mm_v5(self, xm, router_w, C):
        """Bit-exact HiFi2 fp32_dest=True 8x10/8x8 router matmul (PCC=1.000000, top8=100.00%, 0.170 ms @ C=8192)."""
        mt = C // 32
        if self.decode_fast and os.environ.get("PFL_ROUTE_DEC_FAST", "1") == "1" and mt in (4, 8, 16) and (E % 256) == 0:
            is_bf8 = (xm.dtype == ttnn.bfloat8_b)
            ck = ("dec", C, is_bf8)
            pc = self._route_pc_cache.get(ck)
            if pc is None:
                et_n = E // 32
                pcn = et_n // 8
                gy = 4 if mt == 4 else 8
                pcm = mt // gy
                sw = pcn if pcn <= 2 else 1
                sh = pcm if (pcm * sw <= 4) else 1
                bw = 16 if (HT % 16 == 0) else 8
                pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(8, gy),
                    in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
                    out_block_h=pcm, out_block_w=pcn,
                    per_core_M=pcm, per_core_N=pcn, transpose_mcast=False, fused_activation=None,
                )
                self._route_pc_cache[ck] = pc
            return ttnn.matmul(
                xm, router_w, program_config=pc, compute_kernel_config=self._route_ckc_dec,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16,
            )
        if mt < 16 or (mt % 2) != 0:
            return mmcfg.mm(xm, router_w, compute_kernel_config=self._route_ckc, dtype=ttnn.bfloat16)
        is_bf8 = (xm.dtype == ttnn.bfloat8_b)
        ck = (C, is_bf8)
        pc = self._route_pc_cache.get(ck)
        if pc is None:
            et_n = E // 32
            pcn = et_n // 8
            sw = pcn if pcn <= 2 else 1
            gy = 8 if (mt == 64 or mt == 128) else 10
            sh = (2 if sw >= 2 else 4) if (mt == 128 and gy == 8) else (2 if sw * 2 <= 4 else 1)
            bw = 16 if is_bf8 else 8
            pcm = ((mt + gy - 1) // gy + sh - 1) // sh * sh
            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(8, gy),
                in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
                per_core_M=pcm, per_core_N=pcn, transpose_mcast=False, fused_activation=None,
            )
            self._route_pc_cache[ck] = pc
        return ttnn.matmul(
            xm, router_w, program_config=pc, compute_kernel_config=self._route_ckc,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16,
        )

    def _to_rm_v5(self, xm, C, out_mc=None):
        """Balanced 110-core Dual-NOC TILE (bf16 or bf8_b) -> ROW_MAJOR bf16 hardware pack_untilize."""
        MT = C // 32
        if self.decode_fast and C <= 512 and "PFL_URM_SW" not in os.environ:
            sw = 4 if (C <= 128 and HT % 4 == 0) else (8 if HT % 8 == 0 else 16)
        else:
            sw = int(os.environ.get("PFL_URM_SW", "16"))
        in_bf8 = (xm.dtype == ttnn.bfloat8_b)
        use_topo = (os.environ.get("PFL_MOE_TOPO", "0") == "1") and (self._topo_urm is not None)
        mc_o = ttnn.DRAM_MEMORY_CONFIG if out_mc is None else out_mc
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([C, H]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc_o
        )
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct = [HT, sw, self.nc] + acc(xm, out)
        crta = [xm.buffer_address(), out.buffer_address(), MT]
        dfs = []
        if in_bf8:
            dfs.append(("URM_IN_BF8", "1"))
        cdfs = []
        if use_topo:
            dfs.append(("PFG_TOPO_RTA", "1"))
            cdfs.append(("PFG_TOPO_RTA", "1"))
        cb_key = ("urm", sw, in_bf8)
        cbs = self._cb_cache.get(cb_key)
        if cbs is None:
            cbs = [
                self._mk_cb(0, 2 * sw, ttnn.bfloat8_b if in_bf8 else ttnn.bfloat16, 1088 if in_bf8 else 2048),
                self._mk_cb(16, 2 * sw, ttnn.bfloat16, 2048),
            ]
            self._cb_cache[cb_key] = cbs
        if use_topo:
            dkd_u, rta_u = self._topo_urm
            dm_ks = dkd_u("untilize_rm_dm.cpp", [0] + ct, [1] + ct, crta, dfs)
        else:
            rta_u = self._core_id_rta
            dm_ks = self._dual_lr("untilize_rm_dm.cpp", [0] + ct, [1] + ct, crta, dfs)
        cp = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/untilize_rm_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[HT, sw, self.nc],
            runtime_args=rta_u,
            common_runtime_args=[MT],
            config=self._urm_cc,
            defines=cdfs,
        )
        pd = ttnn.ProgramDescriptor(kernels=dm_ks + [cp], semaphores=[], cbs=cbs)
        ttnn.generic_op([xm, out], pd)
        return out

    def _get_cb_v5(self, blk):
        if blk == self.cb_blk and self._cb_cb_v5 is not None:
            return self._cb_cb_v5
        key = ("cb_v5", blk)
        cbs = self._cb_cache.get(key)
        if cbs is None:
            cbs = [
                self._mk_cb(0, 2 * blk, ttnn.bfloat16, 2048),
                self._mk_cb(1, 2 * K, ttnn.bfloat16, 2048),
                self._mk_cb(2, 1, ttnn.uint32, 32 * K * 4),
                self._mk_cb(3, 1, ttnn.bfloat16, 32 * K * 2),
                self._mk_cb(4, 4, ttnn.uint32, 64),
                self._mk_cb(24, K * blk, ttnn.bfloat16, 2048),
                self._mk_cb(16, 2 * blk, ttnn.bfloat16, 2048),
            ]
            self._cb_cache[key] = cbs
        return cbs

    def _get_cb_v5_shf(self, blk, sho_bf8, out_bf8):
        if blk == self.cb_blk and self._cb_cb_v5_shf_map is not None:
            return self._cb_cb_v5_shf_map[(sho_bf8, out_bf8)]
        key = ("cb_v5_shf", blk, sho_bf8, out_bf8)
        cbs = self._cb_cache.get(key)
        if cbs is None:
            cbs = [
                self._mk_cb(0, 2 * blk, ttnn.bfloat16, 2048),
                self._mk_cb(1, 2 * K, ttnn.bfloat16, 2048),
                self._mk_cb(2, 1, ttnn.uint32, 32 * K * 4),
                self._mk_cb(3, 1, ttnn.bfloat16, 32 * K * 2),
                self._mk_cb(4, 4, ttnn.uint32, 64),
                self._mk_cb(5, 2 * blk, ttnn.bfloat8_b if sho_bf8 else ttnn.bfloat16, 1088 if sho_bf8 else 2048),
                self._mk_cb(6, 2, ttnn.bfloat16, 2048),
                self._mk_cb(7, 2, ttnn.bfloat16, 2048),
                self._mk_cb(24, K * blk, ttnn.bfloat16, 2048),
                self._mk_cb(16, 2 * blk, ttnn.bfloat8_b if out_bf8 else ttnn.bfloat16, 1088 if out_bf8 else 2048),
            ]
            self._cb_cache[key] = cbs
        return cbs

    def _run_moecomb(self, y_rm, back, wt, C):
        dec_fast = self.decode_fast and (C <= 512)
        if dec_fast:
            _db = os.environ.get("PFL_MOECOMB_DEC_BLK", "auto").strip().lower()
            if _db == "auto":
                if y_rm.memory_config() == ttnn.L1_MEMORY_CONFIG:
                    blk = 4 if C <= 128 else (8 if C <= 256 else self.cb_blk)
                else:
                    blk = 8 if C <= 128 else self.cb_blk
            else:
                blk = int(_db)
        else:
            blk = self.cb_blk
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, C, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        njobs = (C // 32) * (HT // blk)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct = [HT, blk, K, self.nc] + acc(y_rm, back, wt, out)
        crta_dm = [y_rm.buffer_address(), back.buffer_address(), wt.buffer_address(), out.buffer_address(), njobs]
        crta_cp = [njobs]
        cdfs = [("MOECOMB_LOFI", "1")] if (dec_fast or os.environ.get("PFL_MOECOMB_V5_LOFI", "0") == "1") else []
        kd = lambda src, cta, crta, cfg, dfs=[]: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=cta,
            runtime_args=self._core_id_rta,
            common_runtime_args=crta,
            config=cfg,
            defines=dfs,
        )
        if self.v5:
            dm_ks = self._dual_lr("moecomb_v5_dm.cpp", [0] + ct, [1] + ct, crta_dm)
            cp_k = kd("moecomb_v5_compute.cpp", [HT, blk, K, self.nc], crta_cp, self._cc_cb, cdfs)
            pd = ttnn.ProgramDescriptor(kernels=dm_ks + [cp_k], semaphores=[], cbs=self._get_cb_v5(blk))
        else:
            pd = ttnn.ProgramDescriptor(
                kernels=[
                    kd("moecomb_dm.cpp", [0] + ct, crta_dm, self._rcfg),
                    kd("moecomb_dm.cpp", [1] + ct, crta_dm, self._wcfg),
                    kd("moecomb_compute.cpp", [HT, blk, K, self.nc], crta_cp, self._cc_cb),
                ],
                semaphores=[],
                cbs=self._cb_cb,
            )
        ttnn.generic_op([y_rm, back, wt, out], pd)
        return out

    def _run_moecomb_shf(self, y_rm, back, wt, sh_o, sh_y, sh_h, C):
        """Fused moecomb_v5 + shared expert add in fp32 DEST (opt-in PFL_MOE_SHFUSE=1).
        Supports both (sh_o, sh_y) [o * sigmoid(sh_y[:, 2*sh_h])] and pre-gated sh_o (sh_y=None, SharedFusedBF8)."""
        dec_fast = self.decode_fast and (C <= 512)
        if dec_fast:
            _db = os.environ.get("PFL_MOECOMB_DEC_BLK", "auto").strip().lower()
            if _db == "auto":
                if y_rm.memory_config() == ttnn.L1_MEMORY_CONFIG:
                    blk = 4 if C <= 128 else (8 if C <= 256 else self.cb_blk)
                else:
                    blk = 8 if C <= 128 else self.cb_blk
            else:
                blk = int(_db)
        else:
            blk = self.cb_blk
        out_bf8 = (os.environ.get("PFL_RS_BF8", "0") == "1" and self.ep_n > 1 and C >= 4096)
        sho_bf8 = (sh_o.dtype == ttnn.bfloat8_b)
        pregated = (sh_y is None)
        sh_y_t = sh_o if pregated else sh_y
        use_topo = (os.environ.get("PFL_MOE_TOPO", "0") == "1") and (self._topo_mc is not None)
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, C, H]), ttnn.bfloat8_b if out_bf8 else ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        njobs = (C // 32) * (HT // blk)
        nt_y = HT if pregated else (int(sh_y.shape[-1]) // 32)
        gate_col = 0 if pregated else ((2 * sh_h) // 32)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct = [HT, blk, K, self.nc, nt_y, gate_col] + acc(y_rm, back, wt, sh_o, sh_y_t, out)
        crta_dm = [
            y_rm.buffer_address(), back.buffer_address(), wt.buffer_address(),
            sh_o.buffer_address(), sh_y_t.buffer_address(), out.buffer_address(), njobs,
        ]
        crta_cp = [njobs]
        dfs, cdfs = [], []
        if pregated:
            dfs.append(("MOECOMB_SH_PREGATED", "1"))
            cdfs.append(("MOECOMB_SH_PREGATED", "1"))
        if out_bf8:
            dfs.append(("MOECOMB_OUT_BF8", "1"))
        if sho_bf8:
            dfs.append(("MOECOMB_SHO_BF8", "1"))
            cdfs.append(("MOECOMB_SHO_BF8", "1"))
        if use_topo:
            dfs.append(("PFG_TOPO_RTA", "1"))
            cdfs.append(("PFG_TOPO_RTA", "1"))
        if os.environ.get("PFL_MOECOMB_LOFI", "0") == "1":
            cdfs.append(("MOECOMB_LOFI", "1"))
        bf16_dest = os.environ.get("PFL_MOECOMB_BF16_DEST", "0") == "1"
        if bf16_dest:
            dfs.append(("MOECOMB_BF16_DEST", "1"))
            cdfs.append(("MOECOMB_BF16_DEST", "1"))
        if os.environ.get("PFL_MOECOMB_V6", "1") == "1":
            dfs.append(("MOECOMB_FAST_WR", "1"))
        if use_topo:
            dkd_m, rta_m = self._topo_mc
            dm_ks = dkd_m("moecomb_v5_shf_dm.cpp", [0] + ct, [1] + ct, crta_dm, dfs)
        else:
            rta_m = self._core_id_rta
            dm_ks = self._dual_lr("moecomb_v5_shf_dm.cpp", [0] + ct, [1] + ct, crta_dm, dfs)
        if bf16_dest:
            cc_mc = self._cc_cb_bf16_bf8 if out_bf8 else self._cc_cb_bf16
        else:
            cc_mc = self._cc_cb_bf8 if out_bf8 else self._cc_cb
        cp_k = ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/moecomb_v5_shf_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[HT, blk, K, self.nc],
            runtime_args=rta_m,
            common_runtime_args=crta_cp,
            config=cc_mc,
            defines=cdfs,
        )
        pd = ttnn.ProgramDescriptor(kernels=dm_ks + [cp_k], semaphores=[], cbs=self._get_cb_v5_shf(blk, sho_bf8, out_bf8))
        ttnn.generic_op([y_rm, back, wt, sh_o, sh_y_t, out], pd)
        return out

    def _ensure_shf_weights(self, sh_mod):
        """Ensure sh_mod has native bf8 _shf_p1/_shf_p2/_shf_run packed (on-demand fallback if Q4_SH_FUSE_BF8=0)."""
        if getattr(sh_mod, "_shf_p1", None) is not None and getattr(sh_mod, "_shf_p2", None) is not None:
            return True
        if getattr(sh_mod, "f", None) is None or getattr(sh_mod, "d", None) is None:
            return False
        from shfuse_bf8 import pack_shfuse_p1, pack_shfuse_p2, get_shfuse_runner
        h = int(sh_mod.h)
        f_devs = ttnn.get_device_tensors(sh_mod.f)
        d_devs = ttnn.get_device_tensors(sh_mod.d)
        p1s, p2s = [], []
        for fd, dd in zip(f_devs, d_devs):
            ft_ = ttnn.to_torch(fd).float().reshape(H, -1)
            dt_ = ttnn.to_torch(dd).float().reshape(h, H)
            gp = ft_[:, :h].T.contiguous()
            up = ft_[:, h : 2 * h].T.contiguous()
            sg = ft_[:, 2 * h : 2 * h + 1].T.contiguous()
            dn = dt_.T.contiguous()
            p1s.append(pack_shfuse_p1(gp, up, sg))
            p2s.append(pack_shfuse_p2(dn))
        if len(p1s) == 1:
            mm = ttnn.ReplicateTensorToMesh(self.mesh)
            p1_t, p2_t = p1s[0], p2s[0]
        else:
            mm = ttnn.ShardTensorToMesh(self.mesh, dim=0)
            p1_t = torch.cat(p1s, dim=0)
            p2_t = torch.cat(p2s, dim=0)
        sh_mod._shf_p1 = ttnn.from_torch(
            p1_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
            device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm,
        )
        sh_mod._shf_p2 = ttnn.from_torch(
            p2_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
            device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm,
        )
        sh_mod._shf_run = get_shfuse_runner(self.mesh, ND)
        return True

    def _run_overlap_sh(self, L, xm, C, overlap, l1_out=False):
        """Opt-in PFL_SH_FUSE_BF8=1 / PFL_SH_FUSE_MCAST=1: run 1-op SharedFusedBF8 for M<=256."""
        if (
            (self.sh_fuse_bf8 or self.sh_fuse_mcast)
            and self.shfuse and self.v5
            and C <= 256
            and xm.dtype == ttnn.bfloat16 and xm.layout == ttnn.TILE_LAYOUT
        ):
            sh_mod = self.m.layers[L].get("shared")
            if sh_mod is not None and self._ensure_shf_weights(sh_mod):
                fid_ov = os.environ.get("PFL_SH_FUSE_FID", "")
                if self.sh_fuse_mcast or fid_ov:
                    from shfuse_bf8 import get_shfuse_runner
                    eff_fid = fid_ov if fid_ov else ("LoFi" if self.sh_fuse_mcast else None)
                    run = get_shfuse_runner(self.mesh, ND, fid=eff_fid, mcast_x=self.sh_fuse_mcast)
                else:
                    run = sh_mod._shf_run
                out_mc = ttnn.L1_MEMORY_CONFIG if l1_out else ttnn.DRAM_MEMORY_CONFIG
                return run(xm, sh_mod._shf_p1, sh_mod._shf_p2, memory_config=out_mc)
        return overlap()

    def __call__(self, L, xm, valid, C, overlap=None, xm_sp=None):
        assert C % 32 == 0, f"PfgMoE requires C % 32 == 0, got {C}"
        mdl, mc = self.m, self.mc
        if self.sync or self.split:
            ttnn.synchronize_device(self.mesh)
        t0 = time.time()
        ev_bw = None
        use_gudn_ws = self.native_bf4 and self.gudn_fuse and C <= 512 and (H // 32) % 8 == 0
        use_l1_io = (
            self.gudn_l1_io and self.decode_fast and use_gudn_ws and self.croute
            and self.ep_n == 1 and E == 512 and K == 10 and C <= 256
        )
        use_rt17_cr = (
            self.rt17_croute and self.decode_fast and self.croute
            and self.ep_n == 1 and E == 512 and K == 10 and H == 2560
            and C in (32, 64, 128, 256)
        )
        use_fuse_urm = (
            self.gudn_fuse_urm and self.decode_fast and use_gudn_ws and self.croute
            and C <= 256 and self._cxy_dev is not None
        )
        use_2noc_w = self.gudn_2noc_w and use_l1_io
        if self.croute and ((E == 256 and K == 8) or (E == 512 and K == 10)):
            if valid == 0:
                if OVERLAP_ON and overlap is not None:
                    self.sh_out = overlap()
                return ttnn.zeros([1, 1, C, H], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh)
            use_sp_rt = (os.environ.get("PFL_MOE_SP_ROUTE", "0") == "1") and self.ep_n in (2, 4) and xm_sp is not None and C >= 1024 and (C // self.ep_n) % 32 == 0
            use_rf_dec = (
                not use_sp_rt and not use_rt17_cr
                and self.route_sh_fuse_dec and self.v5 and self.shfuse
                and OVERLAP_ON and overlap is not None and 128 <= C <= 512
                and not (self.sh_fuse_bf8 or self.sh_fuse_mcast)
            )
            if use_rf_dec:
                w_rf = self._get_rf_w(L, native_dt=True)
                rf_out = self._run_rf_mm_dec(xm, w_rf, C, l1_out=use_l1_io)
                sh_cols = int(mdl.layers[L]["shared"].f.shape[-1])
                gidx_dev, back_dev, wt_dev, cnt_dev, nslot = self._run_croute_q4(
                    rf_out, valid, C, lg_stride=int(rf_out.shape[-1]) // 32, lg_col0=sh_cols // 32,
                    l1_out=use_l1_io, compact_y=use_l1_io,
                )
                self.sh_out = self._sh_from_rf_dec(mdl.layers[L]["shared"], rf_out, C, l1_out=use_l1_io)
            elif (not use_sp_rt and os.environ.get("PFL_ROUTE_SH_FUSE", "0") == "1" and self.v5 and self.shfuse
                    and OVERLAP_ON and overlap is not None and C >= 1024 and os.environ.get("PFL_SH_V2", "0") == "1"):
                import fl_sh_pf
                w_rf = self._get_rf_w(L)
                rf_out = self._run_rf_mm(xm, w_rf, C)
                sh_cols = int(mdl.layers[L]["shared"].f.shape[-1])
                gidx_dev, back_dev, wt_dev, cnt_dev, nslot = self._run_croute_q4(
                    rf_out, valid, C, lg_stride=int(rf_out.shape[-1]) // 32, lg_col0=sh_cols // 32
                )
                self.sh_out = fl_sh_pf.sh_from_y(mdl.layers[L]["shared"], rf_out)
            elif use_sp_rt:
                gidx_dev, back_dev, wt_dev, cnt_dev, nslot = self._run_croute_sp(xm_sp, mdl.layers[L]["router"], valid, C)
                if OVERLAP_ON and overlap is not None:
                    self.sh_out = self._run_overlap_sh(L, xm, C, overlap, l1_out=use_l1_io)
            elif use_rt17_cr:
                gidx_dev, back_dev, wt_dev, cnt_dev, nslot = self._run_rt17_croute(
                    L, xm, valid, C, l1_out=use_l1_io, compact_y=use_l1_io
                )
                if OVERLAP_ON and overlap is not None:
                    self.sh_out = self._run_overlap_sh(L, xm, C, overlap, l1_out=use_l1_io)
            else:
                lgd = self._route_mm_v5(xm, mdl.layers[L]["router"], C) if self.v5 else mmcfg.mm(xm, mdl.layers[L]["router"], compute_kernel_config=self._route_ckc, dtype=ttnn.bfloat16)
                gidx_dev, back_dev, wt_dev, cnt_dev, nslot = self._run_croute_q4(
                    lgd, valid, C, l1_out=use_l1_io, compact_y=use_l1_io
                )
                ttnn.deallocate(lgd)
                if OVERLAP_ON and overlap is not None:
                    self.sh_out = self._run_overlap_sh(L, xm, C, overlap, l1_out=use_l1_io)
            mdl.hits[L] += (valid * K, 0)
            self.stats["slots"] += nslot
            self._t("route", t0)
            t0 = time.time()
        else:
            packed_t = None
            if self.route_fast and DEVTOPK and K == 8:
                # Mathematically identical to softmax(256)->topk(8)->renorm + fused large-page 1-D2H topk_pack!
                lgd = self._route_mm_v5(xm, mdl.layers[L]["router"], C) if self.v5 else mmcfg.mm(xm, mdl.layers[L]["router"], compute_kernel_config=self._route_ckc, dtype=ttnn.bfloat16)
                vals, ix = ttnn.topk(lgd, k=K, dim=-1)
                pk_dev = self._run_topk_pack(ix, vals, C)
                if OVERLAP_ON and overlap is not None:
                    hp = ttnn.from_device(ttnn.get_device_tensors(pk_dev)[0], blocking=False)
                    ev = ttnn.record_event(self.mesh)
                    self.sh_out = overlap()
                    ttnn.event_synchronize(ev)
                    packed_t = ttnn.to_torch(hp)
                else:
                    packed_t = mc.host0(pk_dev)
                    if OVERLAP_ON and overlap is not None:
                        self.sh_out = overlap()
                ttnn.deallocate(pk_dev)
            elif DEVTOPK:
                lgd = mmcfg.mm(xm, mdl.layers[L]["router"], compute_kernel_config=ckc(), dtype=ttnn.float32)
                vals, ix = ttnn.topk(ttnn.typecast(ttnn.softmax(lgd, dim=-1), ttnn.bfloat16), k=K, dim=-1)
                if OVERLAP_ON and overlap is not None:
                    ixr = ttnn.to_layout(ix, ttnn.ROW_MAJOR_LAYOUT)
                    vr = ttnn.to_layout(vals, ttnn.ROW_MAJOR_LAYOUT)
                    hi = ttnn.from_device(ttnn.get_device_tensors(ixr)[0], blocking=False)
                    hv = ttnn.from_device(ttnn.get_device_tensors(vr)[0], blocking=False)
                    ev = ttnn.record_event(self.mesh)
                    self.sh_out = overlap()
                    ttnn.event_synchronize(ev)
                    idx = ttnn.to_torch(hi).reshape(C, K).numpy().astype(np.int64) & 0xFFFF
                    w = ttnn.to_torch(hv).float().reshape(C, K).numpy()
                else:
                    idx = mc.host0(ttnn.to_layout(ix, ttnn.ROW_MAJOR_LAYOUT)).reshape(C, K).numpy().astype(np.int64) & 0xFFFF
                    w = mc.host0(ttnn.to_layout(vals, ttnn.ROW_MAJOR_LAYOUT)).float().reshape(C, K).numpy()
                    if OVERLAP_ON and overlap is not None:
                        self.sh_out = overlap()
                w = (w / w.sum(-1, keepdims=True)).astype(np.float32)
            else:
                lgd = mmcfg.mm(xm, mdl.layers[L]["router"], compute_kernel_config=ckc(), dtype=ttnn.float32)
                lg = mc.host0(ttnn.to_layout(lgd, ttnn.ROW_MAJOR_LAYOUT)).float().reshape(C, E)
                if OVERLAP_ON and overlap is not None:
                    self.sh_out = overlap()
                w, idx = torch.topk(torch.softmax(lg, -1), K, dim=-1)
                w = (w / w.sum(-1, keepdim=True)).numpy().astype(np.float32)
                idx = idx.numpy().astype(np.int64)
            if packed_t is None:
                np.add.at(mdl.experts.stats[L], idx[:valid].reshape(-1), 1)
            self._t("route", t0)

            if valid == 0:
                return ttnn.zeros([1, 1, C, H], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh)

            t0 = time.time()
            if packed_t is not None:
                import pf_fast_c
                gidx_np, back_np, wt_np, cnt_buf, nslot = pf_fast_c.moe_plan_packed(packed_t, valid, C, K, E)
                mdl.experts.stats[L] += cnt_buf[:E]
            else:
                gidx_np, back_np, wt_np, cnt_buf, nslot = self._plan(idx, w, valid, C)
            mdl.hits[L] += (valid * K, 0)
            self.stats["slots"] += nslot
            self._t("plan", t0)

            t0 = time.time()
            gidx_dev = ttnn.from_torch(
                torch.from_numpy(gidx_np.view(np.int32)).reshape(nslot, 32).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
            )
            cnt_dev = ttnn.from_torch(
                torch.from_numpy(cnt_buf.view(np.int32)).reshape(1, E + 32).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
            )
            wt_t = wt_np if isinstance(wt_np, torch.Tensor) else torch.from_numpy(wt_np).to(torch.bfloat16)
            use_cq1 = self.moe_cq1 and (L > 0 or os.environ.get("PFL_PLE_CQ1", "0") != "1")
            if use_cq1:
                if C not in self._cq1_bufs:
                    self._cq1_bufs[C] = (
                        ttnn.allocate_tensor_on_device(ttnn.Shape([C // 32, 32 * K]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG),
                        ttnn.allocate_tensor_on_device(ttnn.Shape([C // 32, 32 * K]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG),
                    )
                back_dev, wt_dev = self._cq1_bufs[C]
                if self._cq1_ev_done is not None:
                    ttnn.wait_for_event(1, self._cq1_ev_done)
                hb = ttnn.from_torch(torch.from_numpy(back_np.view(np.int32)).reshape(C // 32, 32 * K).contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
                hw = ttnn.from_torch(wt_t.reshape(C // 32, 32 * K).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                ttnn.copy_host_to_device_tensor(hb, back_dev, cq_id=1)
                ttnn.copy_host_to_device_tensor(hw, wt_dev, cq_id=1)
                ev_bw = ttnn.record_event(self.mesh, 1)
            else:
                back_dev = ttnn.from_torch(
                    torch.from_numpy(back_np.view(np.int32)).reshape(C // 32, 32 * K).contiguous(),
                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                )
                wt_dev = ttnn.from_torch(
                    wt_t.reshape(C // 32, 32 * K).contiguous(),
                    dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                )

        if not use_fuse_urm:
            x_rm = self._to_rm_v5(xm, C, out_mc=(ttnn.L1_MEMORY_CONFIG if use_l1_io else None)) if self.v5 else ttnn.to_layout(ttnn.reshape(xm, (C, H)), ttnn.ROW_MAJOR_LAYOUT)
        else:
            x_rm = None
        pool = mdl.pools[L]
        if self.native_bf4:
            w_gu_n, w_dn_n = self._get_native_weights(L)
            if self.split:
                self._t("gather", t0)
                t0 = time.time()
            from types import SimpleNamespace as _SNS
            I_loc = I // getattr(pool, "tp_moe", 1)
            gu_meta = getattr(pool, "gu", _SNS(K=H, N=2 * I_loc))
            dn_meta = getattr(pool, "dn", _SNS(K=I_loc, N=H))
            if self.gudn_fuse and C <= 512 and (gu_meta.K // 32) % 8 == 0 and (dn_meta.N // 32) % 8 == 0:
                y_mc = ttnn.L1_MEMORY_CONFIG if use_l1_io else ttnn.DRAM_MEMORY_CONFIG
                if use_fuse_urm:
                    y_rm = self._run_pfg_gudn_ws(
                        xm, gidx_dev, w_gu_n, w_dn_n, gu_meta, dn_meta, cnt_dev, nslot, C,
                        y_mc=y_mc, compact_y=use_l1_io, fuse_urm=True, two_noc_w=use_2noc_w,
                    )
                else:
                    y_rm = self._run_pfg_gudn_ws(
                        x_rm, gidx_dev, w_gu_n, w_dn_n, gu_meta, dn_meta, cnt_dev, nslot, C,
                        y_mc=y_mc, compact_y=use_l1_io, fuse_urm=False, two_noc_w=use_2noc_w,
                    )
                    ttnn.deallocate(x_rm)
                ttnn.deallocate(gidx_dev)
                ttnn.deallocate(cnt_dev)
            else:
                mid = self._run_pfg_gu_native(x_rm, gidx_dev, w_gu_n, gu_meta, cnt_dev, nslot, C)
                ttnn.deallocate(x_rm)
                ttnn.deallocate(gidx_dev)
                y_rm = self._run_pfg_dn_native(mid, w_dn_n, dn_meta, cnt_dev, nslot, C)
                ttnn.deallocate(mid)
                ttnn.deallocate(cnt_dev)
            if self.split:
                self._t("ffn", t0)
                t0 = time.time()
        elif self.nopack:
            if self.split:
                self._t("gather", t0)
                t0 = time.time()
            mid = self._run_pfg_gu_gather(x_rm, gidx_dev, pool.gu, self._gtable(L, "gu"), cnt_dev, nslot, C, bfp8_out=(self.dn_rm or self.bfp8a))
            ttnn.deallocate(x_rm)
            ttnn.deallocate(gidx_dev)
        else:
            xs = self._run_moepack(x_rm, gidx_dev, nslot)
            ttnn.deallocate(x_rm)
            ttnn.deallocate(gidx_dev)
            if self.split:
                self._t("gather", t0)
                t0 = time.time()
            mid = self._run_pfg(xs, pool.gu, self._gtable(L, "gu"), cnt_dev, nslot, True, C)
            ttnn.deallocate(xs)

        if not self.native_bf4 and self.dn_rm:
            y_rm = self._run_pfg_dn_rm(mid, pool.dn, self._gtable(L, "dn"), cnt_dev, nslot, C)
            ttnn.deallocate(mid)
            ttnn.deallocate(cnt_dev)
            if self.split:
                self._t("ffn", t0)
                t0 = time.time()
        elif not self.native_bf4:
            y_tile = self._run_pfg(mid, pool.dn, self._gtable(L, "dn"), cnt_dev, nslot, False, C)
            ttnn.deallocate(mid)
            ttnn.deallocate(cnt_dev)
            if self.split:
                self._t("ffn", t0)
                t0 = time.time()
            y_rm = ttnn.to_layout(ttnn.reshape(y_tile, (nslot * 32, H)), ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(y_tile)

        if ev_bw is not None:
            ttnn.wait_for_event(0, ev_bw)
        if self.shfuse and self.v5 and isinstance(self.sh_out, tuple):
            sh_o, sh_y = self.sh_out
            out = self._run_moecomb_shf(y_rm, back_dev, wt_dev, sh_o, sh_y, mdl.layers[L]["shared"].h, C)
            ttnn.deallocate(sh_o)
            ttnn.deallocate(sh_y)
            self.sh_out = "FUSED"
        elif self.shfuse and self.v5 and isinstance(self.sh_out, ttnn.Tensor):
            sh_o = self.sh_out
            out = self._run_moecomb_shf(y_rm, back_dev, wt_dev, sh_o, None, mdl.layers[L]["shared"].h, C)
            ttnn.deallocate(sh_o)
            self.sh_out = "FUSED"
        else:
            out = self._run_moecomb(y_rm, back_dev, wt_dev, C)
        ttnn.deallocate(y_rm)
        if ev_bw is not None:
            self._cq1_ev_done = ttnn.record_event(self.mesh, 0)
        else:
            ttnn.deallocate(back_dev)
            ttnn.deallocate(wt_dev)
        if self.sync:
            ttnn.synchronize_device(self.mesh)
        self._t("back" if self.split else "experts", t0)
        return out
