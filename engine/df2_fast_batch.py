"""Batched Fast DFlash2 5-layer drafter + multi-tile ink_lmh top-16 + vectorized selector walk (B = 2, 4, 8, 12, 16, 32).

Opt-in behind Q4_DF2_BATCH_DRAFT=1 (default OFF).
Supports BOTH Qwen4 (H=2048, NH=16, NKV=2, GROUPS=128, IS_CAUSAL=True) and
Qwen3.8 (H=2560, NH=32, NKV=8, GROUPS=160, IS_CAUSAL=False) dynamically from config.json!
Key optimizations:
  1. Single traced multi-tile forward for B = 2, 4, 8, 12, 16, 32 (M = 32*nt_m, nt_m in {1,2,3,4,8}; B=2 padded in nt_m=1).
  2. On-device df2_prep_batch_dm.cpp: builds emb_d + cos_b + sin_b + mask_d (IS_CAUSAL aware!) from anc_rm [B,H] + 128-B ls_d!
  3. 1-shot multi-tile traced append_ctx_batch directly from unified verify tap_bufs (ALL B=2..32!).
  4. Multi-tile ink_lmh (LMH_MT=2/3): cuts LMHead weight loads by 2-3x!
  5. Coalesced Card-0 D2H via chunked RingAG4.ag_small_rm (1x PCIe x16 readback instead of 4*nt_m over PCIe Gen3 x1!).
"""
import os
import struct
import numpy as np
import torch
import ttnn
from safetensors.torch import load_file

from df2_fast_opt import (
    _fast_rmsn,
    H, FF, NL, NH, NKV, HD, GROUPS, BLOCK, EPS, SCALE, MASK_TOKEN_ID, IS_CAUSAL,
    L1, DRAM, pack_gconv_base, df2_cos_sin,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(_HERE, "kernels")
HT = H // 32
PT = GROUPS // 32

_BATCH_RMSN_CFG = {}
_DEV_EMB_CACHE = {}
_DF2_GEOM80 = {}


def _df2_geom80(dev):
    """80-core (0,0)..(7,9) harvesting-safe geometry for Blackhole (c = y*8 + x, 2-rect physical mcast)."""
    k = id(dev)
    g = _DF2_GEOM80.get(k)
    if g is None:
        w_cores = [ttnn.CoreCoord(c & 7, c >> 3) for c in range(80)]
        w_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 9))])
        pw = [dev.worker_core_from_logical_core(c) for c in w_cores]
        wset = {(p.x, p.y) for p in pw}
        runs = []
        for x in sorted({p.x for p in pw}):
            if runs and x == runs[-1][1] + 1:
                runs[-1][1] = x
            else:
                runs.append([x, x])
        rects = []
        for xa, xb in runs:
            ys = [y for (x, y) in wset if xa <= x <= xb]
            rects.append((xa, min(ys), xb, max(ys)))
        cover = {(x, y) for (xa, ya, xb, yb) in rects for x in range(xa, xb + 1) for y in range(ya, yb + 1)}
        assert 1 <= len(rects) <= 2 and cover == wset, (rects, len(cover), len(wset))
        rt = pw[0]
        r0_idx = 0 if (rects[0][0] <= rt.x <= rects[0][2] and rects[0][1] <= rt.y <= rects[0][3]) else 1
        ra = rects[r0_idx]
        rb = rects[1 - r0_idx] if len(rects) == 2 else (0, 0, 0, 0)
        nA = (ra[2] - ra[0] + 1) * (ra[3] - ra[1] + 1)
        nB = ((rb[2] - rb[0] + 1) * (rb[3] - rb[1] + 1)) if len(rects) == 2 else 0
        assert nA + nB == 80, (ra, rb, nA, nB)
        rta_dm = ttnn.RuntimeArgs()
        rta_cmp = ttnn.RuntimeArgs()
        for c, coord in enumerate(w_cores):
            rl = pw[(c >> 3) * 8]
            rta_dm[coord.x][coord.y] = [c, rl.x, rl.y]
            rta_cmp[coord.x][coord.y] = [c]
        g = (w_cores, w_crs, pw, cover, ra + (nA,), rb + (nB,), rta_dm, rta_cmp)
        _DF2_GEOM80[k] = g
    return g


def _batch_rmsn(x, weight=None, epsilon=1e-5, memory_config=None):
    """Opt-in multi-core WIDTH_SHARDED RMSNorm for H=2560/2048, M<=128 (or M<=256 under Q4_DF2_BATCH_FAST_V2/V3=1)."""
    use_fuse = os.environ.get("Q4_DF2_BATCH_FUSE", "0") == "1"
    use_v2 = (os.environ.get("Q4_DF2_BATCH_FAST_V2", "0") == "1") or (os.environ.get("Q4_DF2_BATCH_FAST_V3", "0") == "1")
    if (os.environ.get("Q4_DF2_BATCH_FAST_RMSN", "0") != "1") and (not use_v2):
        return _fast_rmsn(x, weight=weight, epsilon=epsilon, memory_config=memory_config)
    M = int(x.shape[-2])
    W = int(x.shape[-1])
    max_m = 256 if use_v2 else 128
    if M % 32 != 0 or M > max_m or W not in (2048, 2560):
        return _fast_rmsn(x, weight=weight, epsilon=epsilon, memory_config=memory_config)
    dev = x.device()
    use_80c = (os.environ.get("Q4_DF2_BATCH_RMSN_80C", "0") == "1") or (M > 128)
    use_inplace = use_fuse and (M <= 128)
    key = (id(dev), M, W, use_80c, use_inplace)
    cfg = _BATCH_RMSN_CFG.get(key)
    if cfg is None:
        if use_80c:
            gx, gy = (10, 8) if W == 2560 else (8, 8)  # 80 cores (H=2560) / 64 cores (H=2048), sw=32, bw=1
        else:
            gx, gy = (10, 4) if W == 2560 else (8, 4)  # 40 cores (H=2560) / 32 cores (H=2048), sw=64, bw=2
        sw = W // (gx * gy)
        cg = ttnn.CoreGrid(x=gx, y=gy)
        sh_mc = ttnn.create_sharded_memory_config(
            shape=(M, sw),
            core_grid=cg,
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        pcfg = ttnn.LayerNormShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=(gx, gy),
            subblock_w=1,
            block_h=M // 32,
            block_w=sw // 32,
            inplace=use_inplace,
        )
        cfg = (sh_mc, pcfg)
        _BATCH_RMSN_CFG[key] = cfg
    sh_mc, pcfg = cfg
    xs = ttnn.to_memory_config(x, sh_mc)
    _ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    kw = {"epsilon": epsilon, "program_config": pcfg, "memory_config": sh_mc, "compute_kernel_config": _ckc}
    if weight is not None:
        kw["weight"] = weight
    ys = ttnn.rms_norm(xs, **kw)
    out_mc = memory_config if memory_config is not None else L1
    out = ttnn.to_memory_config(ys, out_mc)
    del xs, ys
    return out


class GConvFusedBatch:
    """HT-core batched DFlash2 grouped_conv (+ optional residual add) for M = 32 * nt_m."""

    def __init__(self, dev):
        self.dev = dev
        self.ht = HT
        self.pt = PT
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(self.ht)]
        self.crs = ttnn.num_cores_to_corerangeset(self.ht, g, True)
        self.rr = ttnn.RuntimeArgs()
        for c_idx, c in enumerate(self.cores):
            self.rr[c.x][c.y] = [c_idx]
        _dft_lofi = (
            (os.environ.get("Q4_DF2_DFT_FID", "").lower() == "lofi")
            or (os.environ.get("Q4_DF2_BATCH_LOFI", "1") == "1")
        )
        self.cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi if _dft_lofi else ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        cb = lambda idx, n, ps=2048: ttnn.CBDescriptor(  # noqa: E731
            total_size=n * ps, core_ranges=self.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=ps)],
        )
        self.cbs_nores = [cb(0, 2), cb(1, 2), cb(2, 1), cb(3, 2), cb(4, 1), cb(5, 2), cb(7, 1, 2560), cb(16, 2)]
        self.cbs_res = self.cbs_nores + [cb(6, 2)]
        self.cbs_sum4_nores = [cb(0, 8), cb(1, 8), cb(2, 1), cb(3, 2), cb(4, 1), cb(5, 2), cb(7, 1, 2560), cb(16, 2)]
        self.cbs_sum4_res = self.cbs_sum4_nores + [cb(6, 2)]
        self._swiglu_cfg = {}
        def _mk_cc_fp32(utd_cbs):
            cc_ = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
            )
            utd = [ttnn.UnpackToDestMode.Default] * 64
            for _ci in utd_cbs:
                utd[_ci] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc_.unpack_to_dest_mode = utd
            return cc_
        # Separate ComputeConfigDescriptors because rmsn80 and gconv_rmsn use distinct FP32 CB indices!
        self.cc_rmsn80 = _mk_cc_fp32((5, 7, 9, 10))
        self.cc_gconv_rmsn = _mk_cc_fp32((13, 15, 18, 19))
        self._inv_h_bits = struct.unpack("<I", struct.pack("<f", float(1.0 / H)))[0]
        self._eps_bits = struct.unpack("<I", struct.pack("<f", float(EPS)))[0]
        self._rmsn80_cbs = None
        self._gconv_rmsn_cbs = {}
        self._fused_ag4_state = {}

    def close(self):
        for st in self._fused_ag4_state.values():
            for pair in st["slots"].values():
                for t in pair:
                    try:
                        ttnn.deallocate(t, force=True)
                    except Exception:
                        pass
            st["slots"].clear()
        self._fused_ag4_state.clear()

    def rmsn80(self, x, norm_w, out_mc=None):
        """1-op 80-core (0,0)..(7,9) harvesting-safe multi-tile RMSNorm (H=2560, M=32*nt_m, HiFi2 FP32)."""
        assert self.ht == 80, f"rmsn80 requires HT=80 (H=2560), got HT={self.ht}"
        M = int(x.shape[2])
        assert M % 32 == 0, M
        nt_m = M // 32
        mc = out_mc if out_mc is not None else x.memory_config()
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc)
        _, w_crs, pw, _, ra, rb, rta_dm, rta_cmp = _df2_geom80(self.dev)
        if self._rmsn80_cbs is None:
            cb = lambda idx, n, fmt=ttnn.bfloat16, ps=2048: ttnn.CBDescriptor(  # noqa: E731
                total_size=n * ps, core_ranges=w_crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=ps)],
            )
            F32 = ttnn.float32
            self._rmsn80_cbs = [
                cb(0, 2), cb(1, 1),
                cb(4, 2, F32, 4096),
                cb(5, 16, F32, 4096), cb(6, 2, F32, 4096), cb(7, 20, F32, 4096),
                cb(8, 2, F32, 4096), cb(9, 2, F32, 4096), cb(10, 2, F32, 4096),
                cb(16, 2),
            ]
        acc = [v for t in (x, norm_w, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [x.buffer_address(), norm_w.buffer_address(), out.buffer_address(), pw[0].x, pw[0].y] + list(ra) + list(rb)
        kd = lambda src, cta, rt, cra_, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=w_crs, compile_time_args=cta, runtime_args=rt, common_runtime_args=cra_, config=cfg,
        )
        kernels = [
            kd("df2_rmsn80_mt_dm.cpp", [0, nt_m] + acc, rta_dm, cra, ttnn.ReaderConfigDescriptor()),
            kd("df2_rmsn80_mt_dm.cpp", [1, nt_m] + acc, rta_dm, cra, ttnn.WriterConfigDescriptor()),
            kd("df2_rmsn80_mt_compute.cpp", [nt_m, self._inv_h_bits, self._eps_bits], rta_cmp, [], self.cc_rmsn80),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=w_crs, initial_value=0) for i in range(3)]
        ttnn.generic_op([x, norm_w, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=self._rmsn80_cbs))
        return out

    def _get_fused_ag4_state(self, ag4):
        st = self._fused_ag4_state.get(id(ag4))
        if st is None:
            gsems = [
                [ttnn.create_global_semaphore(ag4.mesh, ag4._all_cores_crs, 0) for _ in range(16)]
                for _ in range(2)
            ]
            gsem_addrs = [[ttnn.get_global_semaphore_address(g) for g in pair] for pair in gsems]
            edm_cbs = [
                ttnn.CBDescriptor(
                    total_size=4 * 4096, core_ranges=ag4._fuse_crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=4096)],
                ),
                ttnn.CBDescriptor(
                    total_size=4 * 128, core_ranges=ag4._fuse_crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=128)],
                ),
            ]
            st = {"gsems": gsems, "gsem_addrs": gsem_addrs, "edm_cbs": edm_cbs, "slots": {}, "seq": 0}
            self._fused_ag4_state[id(ag4)] = st
        return st

    def gconv_rmsn(self, x, proj, base_pk, norm_w, side, res=None, write_res=True, out_mc=None, block=8, sum_nd=1, ag4=None, ag4_outs=None):
        """1-op 80-core (or 84-core w/ co-scheduled RingAG4 EDMs!) fused [AG4] + Sum4 + GConv + ResAdd + RMSNorm!"""
        assert self.ht == 80, f"gconv_rmsn requires HT=80 (H=2560), got HT={self.ht}"
        M = int(x.shape[2])
        assert M % 32 == 0 and sum_nd in (1, 4), (x.shape, sum_nd)
        nt_m = M // 32
        has_res = 1 if res is not None else 0
        w_res = 1 if write_res else 0
        mc = out_mc if out_mc is not None else x.memory_config()
        h_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc)
        res_out = (
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc)
            if w_res else None
        )
        _, w_crs, pw, cover, ra, rb, rta_dm, rta_cmp = _df2_geom80(self.dev)
        cb_key = (sum_nd, has_res, w_res)
        w_cbs = self._gconv_rmsn_cbs.get(cb_key)
        if w_cbs is None:
            cb = lambda idx, n, ps=2048, fmt=ttnn.bfloat16: ttnn.CBDescriptor(  # noqa: E731
                total_size=n * ps, core_ranges=w_crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=ps)],
            )
            F32 = ttnn.float32
            nx = 8 if sum_nd == 4 else 2
            w_cbs = [
                cb(0, nx), cb(1, nx), cb(2, 1), cb(3, 2), cb(4, 1), cb(5, 2),
                cb(7, 1, 2560), cb(8, 1), cb(10, 2),
                cb(12, 2, 4096, F32),
                cb(13, 16, 4096, F32), cb(14, 2, 4096, F32), cb(15, 20, 4096, F32),
                cb(17, 2, 4096, F32), cb(18, 2, 4096, F32), cb(19, 2, 4096, F32),
                cb(20, 2),
            ]
            if has_res:
                w_cbs.append(cb(6, 2))
            if w_res:
                w_cbs.append(cb(16, 2))
            self._gconv_rmsn_cbs[cb_key] = w_cbs

        res_use = res if has_res else x
        ro_use = res_out if w_res else h_out
        acc_fn = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        kd = lambda src, cta, rt, cra_, cfg, crs_=w_crs, dfs=None: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs_, compile_time_args=cta, runtime_args=rt, common_runtime_args=cra_,
            defines=dfs or [], config=cfg,
        )

        if ag4 is None:
            assert int(x.shape[1]) == sum_nd, (x.shape, sum_nd)
            acc = acc_fn(x, proj, base_pk, res_use, norm_w, ro_use, h_out)
            cra = [
                x.buffer_address(), proj.buffer_address(), base_pk.buffer_address(),
                res_use.buffer_address(), norm_w.buffer_address(), ro_use.buffer_address(), h_out.buffer_address(),
                pw[0].x, pw[0].y,
            ] + list(ra) + list(rb)
            gdefs = [("DF2_BLOCK_SZ", f"{int(block)}u"), ("DF2_HT", f"{self.ht}u"), ("DF2_PT", f"{self.pt}u")]
            ct_dm = [side, has_res, w_res, nt_m, sum_nd] + acc
            kernels = [
                kd("df2_gconv_rmsn_batch_dm.cpp", [0] + ct_dm, rta_dm, cra, ttnn.ReaderConfigDescriptor(), dfs=gdefs),
                kd("df2_gconv_rmsn_batch_dm.cpp", [1] + ct_dm, rta_dm, cra, ttnn.WriterConfigDescriptor(), dfs=gdefs),
                kd("df2_gconv_rmsn_batch_compute.cpp", [has_res, w_res, nt_m, sum_nd, self._inv_h_bits, self._eps_bits], rta_cmp, [], self.cc_gconv_rmsn),
            ]
            sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=w_crs, initial_value=0) for i in range(3)]
            io = [x, proj, base_pk, norm_w, h_out] + ([res] if has_res else []) + ([res_out] if w_res else [])
            ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=w_cbs))
            return h_out, res_out

        # Stage 2 (Q4_DF2_GCONV_RMSN_AG4=1): co-scheduled 4-core EDM AllGather + 80-core gconv+RMSNorm!
        assert sum_nd == 4 and int(x.shape[1]) == 1 and 1 <= nt_m <= 16, (x.shape, sum_nd, nt_m)
        for ep in ag4._fuse_sem_nocs:
            assert (ep.x, ep.y) not in cover, f"EDM core {(ep.x, ep.y)} overlaps worker rects {(ra, rb)}"
        st = self._get_fused_ag4_state(ag4)
        slot = st["seq"] & 1
        st["seq"] += 1
        if ag4_outs is not None:
            o_t = ag4_outs[slot]
        else:
            use_l1 = (M <= 256) and (os.environ.get("Q4_DF2_FUSE_AG4_L1", "1") == "1")
            skey = (M, H, str(x.dtype), use_l1)
            outs = st["slots"].get(skey)
            if outs is None:
                for _ok in [k for k in list(st["slots"].keys()) if k[3]]:
                    for _ot in st["slots"].pop(_ok):
                        ttnn.deallocate(_ot, force=True)
                z = torch.zeros(1, 4, M, H, dtype=torch.bfloat16)
                rep = ttnn.ReplicateTensorToMesh(ag4.mesh)
                mc_ag = L1 if use_l1 else DRAM
                outs = [
                    ttnn.from_torch(z, dtype=x.dtype, layout=ttnn.TILE_LAYOUT, device=ag4.mesh, memory_config=mc_ag, mesh_mapper=rep),
                    ttnn.from_torch(z, dtype=x.dtype, layout=ttnn.TILE_LAYOUT, device=ag4.mesh, memory_config=mc_ag, mesh_mapper=rep),
                ]
                st["slots"][skey] = outs
            o_t = outs[slot]
        gsem_mt_addrs = st["gsem_addrs"][slot][:nt_m]
        nt_rank = nt_m * 80

        acc_w = acc_fn(o_t, proj, base_pk, res_use, norm_w, ro_use, h_out, x)
        acc_ag = acc_fn(x, o_t)
        gdefs = [
            ("DF2_BLOCK_SZ", f"{int(block)}u"), ("DF2_HT", f"{self.ht}u"), ("DF2_PT", f"{self.pt}u"),
            ("DF2_FUSE_AG4", "1"),
        ]
        ct_dm = [side, has_res, w_res, nt_m, 4] + acc_w
        all_crs = ttnn.CoreRangeSet([
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 9)),
            ttnn.CoreRange(ttnn.CoreCoord(9, 0), ttnn.CoreCoord(9, 3)),
        ])
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(7)]
        cbs = w_cbs + st["edm_cbs"]

        dt = lambda t: ttnn.get_device_tensors(t)  # noqa: E731
        x_dts, o_dts, p_dts, b_dts = dt(x), dt(o_t), dt(proj), dt(base_pk)
        r_dts, nw_dts, ro_dts, ho_dts = dt(res_use), dt(norm_w), dt(ro_use), dt(h_out)
        edm0 = ag4._fuse_sem_nocs[0]
        edm_rect = [ra[0], ra[1], ra[2], ra[3], rb[0], rb[1], rb[2], rb[3], ra[4], rb[4], edm0.x, edm0.y]

        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(4):
            x_a_r, o_a_r = x_dts[r].buffer_address(), o_dts[r].buffer_address()
            cra_w = [
                o_a_r, p_dts[r].buffer_address(), b_dts[r].buffer_address(),
                r_dts[r].buffer_address(), nw_dts[r].buffer_address(),
                ro_dts[r].buffer_address(), ho_dts[r].buffer_address(),
                pw[0].x, pw[0].y,
            ] + list(ra) + list(rb) + [x_a_r, r]

            rr_e0, rr_e1, tx_ranges = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), []
            for i, c in enumerate(ag4._fuse_cores):
                is_fwd = i < 2
                tx_range = (3 - r) if is_fwd else r
                exp_sem = r if is_fwd else (3 - r)
                tx_ranges.append(tx_range)
                tx_t0 = 0 if (i % 2 == 0) else 40
                nc = ag4._fuse_sem_nocs[i]
                rr_e0[c.x][c.y] = [i, tx_t0, 40, tx_range]
                rr_e1[c.x][c.y] = [i, tx_t0, 40, tx_range, exp_sem, nc.x, nc.y]
            cra_e = [x_a_r, o_a_r, r] + edm_rect + gsem_mt_addrs

            kernels = [
                kd("df2_gconv_rmsn_batch_dm.cpp", [0] + ct_dm, rta_dm, cra_w, ttnn.ReaderConfigDescriptor(), dfs=gdefs),
                kd("df2_gconv_rmsn_batch_dm.cpp", [1] + ct_dm, rta_dm, cra_w, ttnn.WriterConfigDescriptor(), dfs=gdefs),
                kd("df2_gconv_rmsn_batch_compute.cpp", [has_res, w_res, nt_m, 4, self._inv_h_bits, self._eps_bits], rta_cmp, [], self.cc_gconv_rmsn),
                kd("df2_ag4_edm_dm.cpp", [0, nt_m, 2, nt_rank, 3] + acc_ag, rr_e0, cra_e, ttnn.ReaderConfigDescriptor(), crs_=ag4._fuse_crs),
                kd("df2_ag4_edm_dm.cpp", [1, nt_m, 2, nt_rank, 3] + acc_ag, rr_e1, cra_e, ttnn.WriterConfigDescriptor(), crs_=ag4._fuse_crs, dfs=ag4.defines),
            ]
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            for i, c in enumerate(ag4._fuse_cores):
                if tx_ranges[i] > 0:
                    dst_r = (r + 1) if i < 2 else (r - 1)
                    fa = ttnn.setup_fabric_connection(ag4.fids[r], ag4.fids[dst_r], i % 2, prog, c)
                    prog.kernels[4].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog

        io = [x, o_t, proj, base_pk, norm_w, h_out] + ([res] if has_res else []) + ([res_out] if w_res else [])
        ttnn.generic_op(io, mesh_pd)
        return h_out, res_out

    def swiglu(self, gu, out_mc=None):
        """1-op NT_FF-core fused FP32 SwiGLU: gu [1, 1, M, 2*FF_LOC] -> silu(gate)*up [1, 1, M, FF_LOC]."""
        M = int(gu.shape[2])
        W2 = int(gu.shape[3])
        assert M % 32 == 0 and W2 % 64 == 0, (M, W2)
        W = W2 // 2
        nt_m = M // 32
        nt_ff = W // 32
        cfg = self._swiglu_cfg.get(nt_ff)
        if cfg is None:
            g = self.dev.compute_with_storage_grid_size()
            assert nt_ff <= g.x * g.y, (nt_ff, g.x, g.y)
            cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nt_ff)]
            crs = ttnn.num_cores_to_corerangeset(nt_ff, g, True)
            rr = ttnn.RuntimeArgs()
            for c_idx, c in enumerate(cores):
                rr[c.x][c.y] = [c_idx]
            cb = lambda idx, n: ttnn.CBDescriptor(  # noqa: E731
                total_size=n * 2048, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)],
            )
            cbs = [cb(0, 2), cb(1, 2), cb(16, 2)]
            cfg = (crs, rr, cbs)
            self._swiglu_cfg[nt_ff] = cfg
        crs, rr, cbs = cfg
        mc = out_mc if out_mc is not None else gu.memory_config()
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, W]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc)
        acc_in = ttnn.TensorAccessorArgs(gu).get_compile_time_args()
        acc_out = ttnn.TensorAccessorArgs(out).get_compile_time_args()
        sdefs = [("DF2_SWIGLU_MODE", "1"), ("DF2_HT", f"{nt_ff}u")]
        kd = lambda src, cta, rt, cra, cfg_, dfs=None: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=cta, runtime_args=rt, common_runtime_args=cra, config=cfg_,
            defines=dfs or [],
        )
        kernels = [
            kd("df2_gconv_batch_reader.cpp", [nt_m] + acc_in, rr, [gu.buffer_address()], ttnn.ReaderConfigDescriptor(), dfs=sdefs),
            kd("df2_gconv_batch_writer.cpp", [nt_m] + acc_out, rr, [out.buffer_address()], ttnn.WriterConfigDescriptor(), dfs=sdefs),
            kd("df2_gconv_batch_compute.cpp", [nt_m], [], [], self.cc, dfs=sdefs),
        ]
        ttnn.generic_op([gu, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out

    def __call__(self, x, proj, base_pk, side, res=None, out_mc=None, block=8, sum_nd=1, fast=False, v2=False):
        M = int(x.shape[2])
        assert M % 32 == 0 and sum_nd in (1, 4) and int(x.shape[1]) == sum_nd, (x.shape, sum_nd)
        nt_m = M // 32
        has_res = 1 if res is not None else 0
        mc = out_mc if out_mc is not None else x.memory_config()
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        cra_r = [x.buffer_address(), proj.buffer_address(), base_pk.buffer_address()] + ([res.buffer_address()] if has_res else [])
        cra_w = [out.buffer_address()]
        rct = [side, has_res, nt_m, sum_nd] + acc(x, proj, base_pk, res if has_res else x)
        wct = [nt_m] + acc(out)
        fdef = [("DF2_GCONV_FAST", "1")] if fast else []
        v2def = [("DF2_GCONV_V2", "1")] if v2 else []
        gdefs = [("DF2_BLOCK_SZ", f"{int(block)}u"), ("DF2_HT", f"{self.ht}u"), ("DF2_PT", f"{self.pt}u")] + fdef + v2def
        wdefs = [("DF2_HT", f"{self.ht}u")] + fdef
        kd = lambda src, cta, rt, cra, cfg, dfs=None: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=cta, runtime_args=rt, common_runtime_args=cra, config=cfg,
            defines=dfs or [],
        )
        kernels = [
            kd("df2_gconv_batch_reader.cpp", rct, self.rr, cra_r, ttnn.ReaderConfigDescriptor(), dfs=gdefs),
            kd("df2_gconv_batch_writer.cpp", wct, self.rr, cra_w, ttnn.WriterConfigDescriptor(), dfs=wdefs),
            kd("df2_gconv_batch_compute.cpp", [has_res, nt_m, sum_nd], [], [], self.cc, dfs=fdef),
        ]
        cbs = (self.cbs_sum4_res if has_res else self.cbs_sum4_nores) if sum_nd == 4 else (self.cbs_res if has_res else self.cbs_nores)
        io = [x, proj, base_pk] + ([res] if has_res else []) + [out]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out


def _cfg_batch(dev, m, n, k, bw=8, act=None, mm_opt=False, v3=False, bw_override=0):
    """Build 1D-mcast (M<=96, or M<=128 if mm_opt and 1D uses >= 2D cores) or 2D-mcast matmul config (sh*sw <= 4)."""
    grid = dev.compute_with_storage_grid_size()
    mt, nt, kt = m // 32, n // 32, k // 32
    if bw_override > 0:
        bw = min(bw_override, kt)
    elif mm_opt and bw == 8 and kt % 16 == 0:
        bw = 16
    elif v3 and bw == 8 and kt % 12 == 0:
        bw = 12
    while kt % bw:
        bw -= 1
    fa = None if act is None else ttnn.UnaryWithParam(act)

    best_2d, best_xy = -1, (1, 1)
    for cy in range(1, min(grid.y, mt) + 1):
        if mt % cy:
            continue
        for cx in range(1, min(grid.x, nt) + 1):
            if nt % cx:
                continue
            sc = cx * cy
            if sc > best_2d:
                best_2d, best_xy = sc, (cx, cy)

    if mt <= (4 if mm_opt else 3):
        best = 1
        for c in range(1, min(grid.x * grid.y, nt) + 1):
            if nt % c == 0:
                for cx in range(min(c, grid.x), 0, -1):
                    if c % cx == 0 and c // cx <= grid.y:
                        best = c
                        break
        if (not mm_opt) or (best >= best_2d):
            cx = next(x for x in range(min(best, grid.x), 0, -1) if best % x == 0 and best // x <= grid.y)
            cy = best // cx
            pcn = nt // best
            sh = 4 if (v3 and mt % 4 == 0 and pcn == 1) else (2 if (mm_opt and mt % 2 == 0 and pcn <= 2) else 1)
            sw = max(d for d in range(min(4 // sh, pcn), 0, -1) if pcn % d == 0)
            return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy),
                in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
                out_block_h=mt, out_block_w=pcn,
                per_core_M=mt, per_core_N=pcn,
                fuse_batch=True, fused_activation=fa, mcast_in0=True,
            )
    cx, cy = best_xy
    pcm, pcn = mt // cy, nt // cx
    sh = 4 if (v3 and pcm % 4 == 0 and pcn == 1) else (2 if (pcm % 2 == 0 and pcn <= 2) else 1)
    sw = max(d for d in range(min(4 // sh, pcn), 0, -1) if pcn % d == 0)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy),
        in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
        per_core_M=pcm, per_core_N=pcn,
        transpose_mcast=False, fused_activation=fa,
    )


class DraftLinBatch:
    """Batched 1D/2D-mcast drafter linear for M = 32, 64, 96, 128, 256."""

    def __init__(self, dev, w_kn_torch, ckc, wdtype=ttnn.bfloat8_b, act=None, bw=8, mapper=None):
        self.dev = dev
        mm = mapper if mapper is not None else ttnn.ReplicateTensorToMesh(dev)
        self.w = ttnn.from_torch(w_kn_torch.contiguous(), dtype=wdtype, layout=ttnn.TILE_LAYOUT,
                                 device=dev, memory_config=DRAM, mesh_mapper=mm)
        self.K, self.N = int(self.w.shape[-2]), int(self.w.shape[-1])
        self.ckc = ckc
        self.act = act
        self.bw = bw
        self._cfgs = {}

    def __call__(self, x, out_mc=None):
        M = ((int(x.shape[2]) + 31) // 32) * 32
        use_v3 = os.environ.get("Q4_DF2_BATCH_FAST_V3", "0") == "1"
        mm_opt = (
            (os.environ.get("Q4_DF2_MM_OPT", "0") == "1")
            or (os.environ.get("Q4_DF2_BATCH_MM_OPT", "0") == "1")
            or (os.environ.get("Q4_DF2_BATCH_FUSE", "0") == "1")
            or (os.environ.get("Q4_DF2_BATCH_FAST_V2", "0") == "1")
            or use_v3
        )
        bw_ov = int(os.environ.get("Q4_DF2_BATCH_MM_BW", "0") or "0")
        key = (M, mm_opt, use_v3, bw_ov)
        cfg = self._cfgs.get(key)
        if cfg is None:
            cfg = _cfg_batch(self.dev, M, self.N, self.K, bw=self.bw, act=self.act, mm_opt=mm_opt, v3=use_v3, bw_override=bw_ov)
            self._cfgs[key] = cfg
        mc = out_mc if out_mc is not None else L1
        return ttnn.matmul(x, self.w, program_config=cfg, compute_kernel_config=self.ckc,
                           dtype=ttnn.bfloat16, memory_config=mc)


class FastDFlash2Batch:
    """Batched 5-layer DFlash2 drafter for B = 4, 8, 12, 16, 32 (M = B * 8 = 32, 64, 96, 128, 256)."""

    def __init__(self, dev, ckpt_path="/models/df2/model.safetensors", wdtype="bf8", hifi=2, mc=None):
        self.dev = dev
        self.mc = mc
        self.nd = dev.get_num_devices()
        self.tp4 = (
            (os.environ.get("Q4_DF2_BATCH_TP4", "0") == "1")
            and (self.nd == 4)
            and (NH % 4 == 0)
            and (NKV % 4 == 0)
            and (FF % 128 == 0)
        )
        self.nh_loc = NH // 4 if self.tp4 else NH
        self.nkv_loc = NKV // 4 if self.tp4 else NKV
        self.ff_loc = FF // 4 if self.tp4 else FF
        if self.tp4:
            if mc is not None:
                _get_ag = getattr(mc, "_get_ring_ag4_mt", None) or getattr(mc, "_get_ring_ag4", None)
                self._ag4 = _get_ag() if _get_ag is not None else None
            else:
                from fl_ccl4 import RingAG4
                self._ag4 = RingAG4(dev)
            assert self._ag4 is not None, "Q4_DF2_BATCH_TP4=1 requires RingAG4 on 4 cards"
        else:
            self._ag4 = None

        self.sd = load_file(ckpt_path)
        if os.environ.get("Q4_DF2_DRAFTER_BF4", "0") == "1":
            wdtype = "bf4"
        self.wd = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}[wdtype]
        self._batch_lofi = os.environ.get("Q4_DF2_BATCH_LOFI", "1") == "1"
        _dft_lofi = os.environ.get("Q4_DF2_DFT_FID", "").lower() == "lofi" or wdtype == "bf4"
        if self._batch_lofi:
            fid = ttnn.MathFidelity.LoFi
            _fp32_acc = True
        elif _dft_lofi:
            fid = ttnn.MathFidelity.LoFi
            _fp32_acc = False
        else:
            fid = ttnn.MathFidelity.HiFi2 if hifi == 2 else ttnn.MathFidelity.HiFi4
            _fp32_acc = True
        self.ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=_fp32_acc, packer_l1_acc=True,
        )
        if self._batch_lofi:
            print(f"[LEVER DF2_BATCH_LOFI active] LoFi + fp32_dest_acc_en=True (wdtype={wdtype}, ZERO requantization)", flush=True)
        self.gconv = GConvFusedBatch(dev)
        _sdpa_kc = int(os.environ.get("Q4_DF2_BATCH_SDPA_KC", "128") or "128")
        self._sdpa_kc = _sdpa_kc
        self._sdpa_pcfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
            q_chunk_size=32, k_chunk_size=_sdpa_kc,
        )
        self._draft_l1 = os.environ.get("Q4_DF2_DRAFT_L1", "0") == "1"
        _g0 = dev.compute_with_storage_grid_size()
        self._fuse = (os.environ.get("Q4_DF2_BATCH_FUSE", "0") == "1")
        self._fast_v3 = (os.environ.get("Q4_DF2_BATCH_FAST_V3", "0") == "1")
        self._fast_v2 = (os.environ.get("Q4_DF2_BATCH_FAST_V2", "0") == "1") or self._fast_v3
        self._fuse_gu = (self._fuse or (os.environ.get("Q4_DF2_BATCH_FUSE_GU", "0") == "1")) and ((self.ff_loc // 32) <= _g0.x * _g0.y)
        self._gconv_fast = self._fuse or (os.environ.get("Q4_DF2_GCONV_FAST", "0") == "1")
        self._gconv_rmsn_ag4 = (os.environ.get("Q4_DF2_GCONV_RMSN_AG4", "0") == "1") and self.tp4 and (HT == 80)
        self._gconv_rmsn = (self._gconv_rmsn_ag4 or (os.environ.get("Q4_DF2_GCONV_RMSN", "0") == "1")) and (HT == 80)
        self._qkv_v2_cache = {}
        self._app_v2_cache = {}
        self._pack_v2_cache = {}
        self._sdpa_v2 = os.environ.get("Q4_DF2_BATCH_SDPA_V2", "1") == "1"
        self._sdpa_v2_cache = {}
        self._scale_bits = struct.unpack("<I", struct.pack("<f", float(SCALE)))[0]
        self._sdpa_v2_cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2 if hifi == 2 else ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        self._ag4_l1 = (os.environ.get("Q4_DF2_BATCH_AG4_L1", "1") == "1") and self.tp4
        self._ag4_l1_slots = {}

        def mk_lin(w_nk, act=None, bw=8):
            return DraftLinBatch(dev, w_nk.float().T.contiguous(), self.ckc, wdtype=self.wd, act=act, bw=bw)

        rep = ttnn.ReplicateTensorToMesh(dev)
        sh0 = ttnn.ShardTensorToMesh(dev, dim=0) if self.tp4 else None

        def mk_lin_sh(parts_kn, act=None, bw=8):
            w_cat = torch.cat([x.float().contiguous() for x in parts_kn], dim=0).contiguous()
            lin = DraftLinBatch(dev, w_cat, self.ckc, wdtype=self.wd, act=act, bw=bw, mapper=sh0)
            assert lin.K == int(parts_kn[0].shape[0]) and lin.N == int(parts_kn[0].shape[1]), (lin.K, lin.N, parts_kn[0].shape)
            return lin

        def up_norm(w):
            return ttnn.from_torch(w.float().reshape(1, 1, 1, -1).contiguous(), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=rep)

        self.fc = ttnn.from_torch(self.sd["fc.weight"].float().T.contiguous(), dtype=self.wd,
                                  layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=rep)
        self.hn = up_norm(self.sd["hidden_norm.weight"])
        self.fn = up_norm(self.sd["norm.weight"])

        self.layers = []
        for i in range(NL):
            p = f"layers.{i}."
            q_w = self.sd[p + "self_attn.q_proj.weight"]
            k_w = self.sd[p + "self_attn.k_proj.weight"]
            v_w = self.sd[p + "self_attn.v_proj.weight"]
            o_w = self.sd[p + "self_attn.o_proj.weight"]
            g_w = self.sd[p + "mlp.gate_proj.weight"]
            u_w = self.sd[p + "mlp.up_proj.weight"]
            d_w = self.sd[p + "mlp.down_proj.weight"]
            ab0, ab1 = pack_gconv_base(self.sd[p + "attention_conv.base_kernel"], dev)
            mb0, mb1 = pack_gconv_base(self.sd[p + "mlp_conv.base_kernel"], dev)
            if self.tp4:
                qh, kh, vh = self.nh_loc * HD, self.nkv_loc * HD, self.nkv_loc * HD
                ff_l = self.ff_loc
                qkv_lin = mk_lin_sh([
                    torch.cat([q_w[c * qh:(c + 1) * qh],
                               k_w[c * kh:(c + 1) * kh],
                               v_w[c * vh:(c + 1) * vh]], dim=0).T
                    for c in range(4)
                ], bw=8)
                kv_ctx_cat = torch.cat([
                    torch.cat([k_w[c * kh:(c + 1) * kh], v_w[c * vh:(c + 1) * vh]], dim=0).float().T.contiguous()
                    for c in range(4)
                ], dim=0).contiguous()
                kv_ctx_t = ttnn.from_torch(kv_ctx_cat, dtype=self.wd, layout=ttnn.TILE_LAYOUT,
                                           device=dev, memory_config=DRAM, mesh_mapper=sh0)
                o_lin = mk_lin_sh([o_w[:, c * qh:(c + 1) * qh].T for c in range(4)], bw=8)
                if self._fuse_gu:
                    gu_lin = mk_lin_sh([
                        torch.cat([g_w[c * ff_l:(c + 1) * ff_l], u_w[c * ff_l:(c + 1) * ff_l]], dim=0).T
                        for c in range(4)
                    ], bw=8)
                    gate_lin, up_lin = None, None
                else:
                    gu_lin = None
                    gate_lin = mk_lin_sh([g_w[c * ff_l:(c + 1) * ff_l].T for c in range(4)], act=ttnn.UnaryOpType.SILU, bw=8)
                    up_lin = mk_lin_sh([u_w[c * ff_l:(c + 1) * ff_l].T for c in range(4)], bw=8)
                down_lin = mk_lin_sh([d_w[:, c * ff_l:(c + 1) * ff_l].T for c in range(4)], bw=8)
            else:
                qkv_w = torch.cat([q_w, k_w, v_w], dim=0)
                kv_w = torch.cat([k_w, v_w], dim=0)
                qkv_lin = mk_lin(qkv_w, bw=8)
                kv_ctx_t = ttnn.from_torch(kv_w.float().T.contiguous(), dtype=self.wd,
                                           layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=rep)
                o_lin = mk_lin(o_w, bw=8)
                if self._fuse_gu:
                    gu_lin = mk_lin(torch.cat([g_w, u_w], dim=0), bw=8)
                    gate_lin, up_lin = None, None
                else:
                    gu_lin = None
                    gate_lin = mk_lin(g_w, act=ttnn.UnaryOpType.SILU, bw=8)
                    up_lin = mk_lin(u_w, bw=8)
                down_lin = mk_lin(d_w, bw=8)
            self.layers.append(dict(
                in_norm=up_norm(self.sd[p + "input_layernorm.weight"]),
                post_norm=up_norm(self.sd[p + "post_attention_layernorm.weight"]),
                akp=mk_lin(self.sd[p + "attention_conv.kernel_projection.weight"], bw=8),
                ab0=ab0, ab1=ab1,
                qkv=qkv_lin,
                kv_ctx=kv_ctx_t,
                qn=up_norm(self.sd[p + "self_attn.q_norm.weight"]),
                kn=up_norm(self.sd[p + "self_attn.k_norm.weight"]),
                o=o_lin,
                mkp=mk_lin(self.sd[p + "mlp_conv.kernel_projection.weight"], bw=8),
                mb0=mb0, mb1=mb1,
                gu=gu_lin,
                gate=gate_lin,
                up=up_lin,
                down=down_lin,
            ))

        # Static kernel descriptors for (nh_loc+2*nkv_loc)-core df2_qkv_rope_batch and min(64, nh_loc*4)-core df2_attn_pack
        g = dev.compute_with_storage_grid_size()
        self._nc_qkv = self.nh_loc + 2 * self.nkv_loc  # 12 TP4 / 48 unsharded Qwen3.8, 20 Qwen4
        self._cores_qkv = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(self._nc_qkv)]
        self._crs_qkv = ttnn.num_cores_to_corerangeset(self._nc_qkv, g, True)
        self._rr_qkv = ttnn.RuntimeArgs()
        for i, c in enumerate(self._cores_qkv):
            self._rr_qkv[c.x][c.y] = [i]
        cb_q = lambda crs, idx, n, fmt, pg: ttnn.CBDescriptor(  # noqa: E731
            total_size=pg * n, core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=pg)],
        )
        self._cbs_qkv = [
            cb_q(self._crs_qkv, 0, 8, ttnn.bfloat16, 2048), cb_q(self._crs_qkv, 1, 8, ttnn.bfloat16, 2048),
            cb_q(self._crs_qkv, 2, 8, ttnn.bfloat16, 2048), cb_q(self._crs_qkv, 3, 4, ttnn.bfloat16, 2048),
            cb_q(self._crs_qkv, 4, 1, ttnn.bfloat16, 2048), cb_q(self._crs_qkv, 5, 8, ttnn.bfloat16, 2048),
            cb_q(self._crs_qkv, 6, 4, ttnn.bfloat16, 2048),
            cb_q(self._crs_qkv, 12, 4, ttnn.float32, 4096), cb_q(self._crs_qkv, 13, 1, ttnn.float32, 4096),
            cb_q(self._crs_qkv, 14, 4, ttnn.float32, 4096), cb_q(self._crs_qkv, 15, 4, ttnn.float32, 4096),
            cb_q(self._crs_qkv, 16, 8, ttnn.bfloat16, 2048), cb_q(self._crs_qkv, 17, 4, ttnn.float32, 4096),
            cb_q(self._crs_qkv, 18, 4, ttnn.float32, 4096),
        ]
        self._cc_qkv = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False,
        )
        self._eps_bits = struct.unpack("<I", struct.pack("<f", EPS))[0]

        self._nc_pack = min(64, self.nh_loc * 4)
        assert (self.nh_loc * 4) % self._nc_pack == 0, (self.nh_loc, self._nc_pack)
        self._cores_pack = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(self._nc_pack)]
        self._crs_pack = ttnn.num_cores_to_corerangeset(self._nc_pack, g, True)
        self._rr_pack = ttnn.RuntimeArgs()
        for i, c in enumerate(self._cores_pack):
            self._rr_pack[c.x][c.y] = [i]
        self._cbs_pack = [ttnn.CBDescriptor(
            total_size=2048, core_ranges=self._crs_pack,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        )]

        # Fused 5-layer batched ctx-KV append weights & CBs ((2*NL*nkv_loc) cores = 20 TP4 / 80 unsharded Qwen3.8, 20 Qwen4)
        self._nc_app = 2 * NL * self.nkv_loc
        self._cores_app = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(self._nc_app)]
        self._crs_app = ttnn.num_cores_to_corerangeset(self._nc_app, g, True)
        self._rr_app_c = ttnn.RuntimeArgs()
        for i, c in enumerate(self._cores_app):
            self._rr_app_c[c.x][c.y] = [i]
        ks_w, vs_w, kns = [], [], []
        for i in range(NL):
            p = f"layers.{i}.self_attn."
            ks_w.append(self.sd[p + "k_proj.weight"].float().T)
            vs_w.append(self.sd[p + "v_proj.weight"].float().T)
            kns.append(self.sd[p + "k_norm.weight"].float().reshape(1, 1, 1, HD))
        self._fc_lin = DraftLinBatch(dev, self.sd["fc.weight"].float().T.contiguous(), self.ckc, wdtype=self.wd, bw=8)
        if self.tp4:
            kh = self.nkv_loc * HD
            kv_all_parts = [
                torch.cat([w[:, c * kh:(c + 1) * kh] for w in ks_w] +
                          [w[:, c * kh:(c + 1) * kh] for w in vs_w], dim=1)
                for c in range(4)
            ]
            self._kv_all_lin = mk_lin_sh(kv_all_parts, bw=8)
        else:
            self._kv_all_lin = DraftLinBatch(dev, torch.cat(ks_w + vs_w, dim=1).contiguous(), self.ckc, wdtype=self.wd, bw=8)
        self._kn_all_d = ttnn.from_torch(torch.cat(kns, dim=0).contiguous(), dtype=ttnn.bfloat16,
                                         layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=rep)
        self._cbs_app = [
            cb_q(self._crs_app, 0, 8, ttnn.bfloat16, 2048), cb_q(self._crs_app, 1, 8, ttnn.bfloat16, 2048),
            cb_q(self._crs_app, 2, 8, ttnn.bfloat16, 2048), cb_q(self._crs_app, 3, 4, ttnn.bfloat16, 2048),
            cb_q(self._crs_app, 4, 1, ttnn.bfloat16, 2048), cb_q(self._crs_app, 5, 8, ttnn.bfloat16, 2048),
            cb_q(self._crs_app, 6, 8, ttnn.bfloat16, 2048), cb_q(self._crs_app, 7, 1, ttnn.uint32, 256),
            cb_q(self._crs_app, 12, 4, ttnn.float32, 4096), cb_q(self._crs_app, 13, 1, ttnn.float32, 4096),
            cb_q(self._crs_app, 14, 4, ttnn.float32, 4096), cb_q(self._crs_app, 15, 4, ttnn.float32, 4096),
            cb_q(self._crs_app, 16, 8, ttnn.bfloat16, 2048), cb_q(self._crs_app, 17, 4, ttnn.float32, 4096),
            cb_q(self._crs_app, 18, 4, ttnn.float32, 4096),
        ]
        if self.tp4:
            print(f"[LEVER DF2_BATCH_TP4 active] 4-card TP4-sharded batched drafter (NH={self.nh_loc}/{NH}, NKV={self.nkv_loc}/{NKV}, FF={self.ff_loc}/{FF}, gconv_batch_sum4, fuse={int(self._fuse)})", flush=True)

    def build_ctx_kv_one(self, taps_dev, cos_ctx, sin_ctx):
        """Build context KV [1, nkv_loc, MAXC, HD] per layer for one stream from taps [1, 1, MAXC, 5*H]."""
        T = int(taps_dev.shape[2])
        nkv = self.nkv_loc
        ctx = ttnn.rms_norm(ttnn.matmul(taps_dev, self.fc, compute_kernel_config=self.ckc, dtype=ttnn.bfloat16),
                            epsilon=EPS, weight=self.hn)
        kv = []
        for lay in self.layers:
            kv_p = ttnn.matmul(ctx, lay["kv_ctx"], compute_kernel_config=self.ckc, dtype=ttnn.bfloat16)
            ks = [ttnn.slice(kv_p, [0, 0, 0, h * HD], [1, 1, T, (h + 1) * HD]) for h in range(nkv)]
            vs = [ttnn.slice(kv_p, [0, 0, 0, (nkv + h) * HD], [1, 1, T, (nkv + h + 1) * HD]) for h in range(nkv)]
            k = ttnn.rms_norm(ttnn.concat(ks, dim=1) if nkv > 1 else ks[0], epsilon=EPS, weight=lay["kn"])
            k = ttnn.experimental.rotary_embedding(k, cos_ctx, sin_ctx)
            if int(k.shape[2]) != T:
                k = ttnn.slice(k, [0, 0, 0, 0], [1, nkv, T, HD])
            v = ttnn.concat(vs, dim=1) if nkv > 1 else vs[0]
            kv.append((k, v))
            del kv_p, ks, vs
        del ctx
        return kv

    def append_ctx_kv_batch(self, taps_m, cos_b, sin_b, kv_buf, pos_dev, B=4, block=8):
        """1-shot trace-safe O(1) batched append of keep[b] committed tap rows per stream for ALL B in {4,8,12,16,32}."""
        M = int(taps_m.shape[2])
        nt_m = (M + 31) // 32
        nt_h = (int(kv_buf[0][0].shape[2]) + 31) // 32
        nkv = self.nkv_loc
        _mm_opt = (os.environ.get("Q4_DF2_MM_OPT", "0") == "1") or (os.environ.get("Q4_DF2_BATCH_MM_OPT", "0") == "1") or self._fuse or self._fast_v2
        _max_l1_m = 256 if self._fast_v3 else 128
        imc = L1 if (M <= 64 or (_mm_opt and self.tp4 and self._draft_l1 and M <= _max_l1_m)) else DRAM
        ctx = _batch_rmsn(self._fc_lin(taps_m, out_mc=imc), epsilon=EPS, weight=self.hn, memory_config=imc)
        kv_all = self._kv_all_lin(ctx, out_mc=imc)
        del ctx
        io_a = [kv_all, cos_b, sin_b, self._kn_all_d, pos_dev, kv_buf[0][0]]
        acc_ = [v for t in io_a for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cr_a = [kv_all.buffer_address(), cos_b.buffer_address(), sin_b.buffer_address(),
                self._kn_all_d.buffer_address(), pos_dev.buffer_address()]
        n_k = NL * nkv
        g = self.dev.compute_with_storage_grid_size()
        max_c = g.x * g.y
        tm_par = min(nt_m, max_c // self._nc_app) if (self._fast_v2 and nt_m > 1 and max_c >= 2 * self._nc_app) else 1
        if tm_par > 1:
            # Prefer exact divisor of nt_m (e.g. 4 for nt_m=8 -> 80 cores, 2 tm/core!)
            for d_ in range(tm_par, 0, -1):
                if nt_m % d_ == 0:
                    tm_par = d_
                    break
            cfg_a = self._app_v2_cache.get(tm_par)
            if cfg_a is None:
                n_tot = tm_par * self._nc_app
                cores_a = [ttnn.CoreCoord(k % g.x, k // g.x) for k in range(n_tot)]
                crs_a = ttnn.num_cores_to_corerangeset(n_tot, g, True)
                cb_q = lambda crs_, idx_, n_, fmt_, pg_: ttnn.CBDescriptor(  # noqa: E731
                    total_size=pg_ * n_, core_ranges=crs_,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx_, data_format=fmt_, page_size=pg_)],
                )
                cbs_a = [
                    cb_q(crs_a, 0, 8, ttnn.bfloat16, 2048), cb_q(crs_a, 1, 8, ttnn.bfloat16, 2048),
                    cb_q(crs_a, 2, 8, ttnn.bfloat16, 2048), cb_q(crs_a, 3, 4, ttnn.bfloat16, 2048),
                    cb_q(crs_a, 4, 1, ttnn.bfloat16, 2048), cb_q(crs_a, 5, 8, ttnn.bfloat16, 2048),
                    cb_q(crs_a, 6, 8, ttnn.bfloat16, 2048), cb_q(crs_a, 7, 1, ttnn.uint32, 256),
                    cb_q(crs_a, 12, 4, ttnn.float32, 4096), cb_q(crs_a, 13, 1, ttnn.float32, 4096),
                    cb_q(crs_a, 14, 4, ttnn.float32, 4096), cb_q(crs_a, 15, 4, ttnn.float32, 4096),
                    cb_q(crs_a, 16, 8, ttnn.bfloat16, 2048), cb_q(crs_a, 17, 4, ttnn.float32, 4096),
                    cb_q(crs_a, 18, 4, ttnn.float32, 4096),
                ]
                cfg_a = (cores_a, crs_a, cbs_a)
                self._app_v2_cache[tm_par] = cfg_a
            cores_a, crs_a, cbs_a = cfg_a
            tm_per = nt_m // tm_par
            rr_app = ttnn.RuntimeArgs()
            rr_app_c = ttnn.RuntimeArgs()
            for p_ in range(tm_par):
                tm0 = p_ * tm_per
                for i in range(self._nc_app):
                    c = cores_a[p_ * self._nc_app + i]
                    is_v = 1 if i >= n_k else 0
                    idx = i - n_k if is_v else i
                    L_, h_ = divmod(idx, nkv)
                    rr_app[c.x][c.y] = [i, L_, h_, kv_buf[L_][is_v].buffer_address(), tm0, tm_per]
                    rr_app_c[c.x][c.y] = [i, tm_per]
            adefs = [("DF2_NL", f"{NL}u"), ("DF2_NKV", f"{nkv}u"), ("DF2_BLOCK_SZ", f"{int(block)}u"), ("DF2_QKV_TM_PAR", "1")]
            cdefs = [("DF2_QKV_TM_PAR", "1")]
        else:
            crs_a, cbs_a, rr_app_c = self._crs_app, self._cbs_app, self._rr_app_c
            rr_app = ttnn.RuntimeArgs()
            for i, c in enumerate(self._cores_app):
                is_v = 1 if i >= n_k else 0
                idx = i - n_k if is_v else i
                L_, h_ = divmod(idx, nkv)
                rr_app[c.x][c.y] = [i, L_, h_, kv_buf[L_][is_v].buffer_address()]
            adefs = [("DF2_NL", f"{NL}u"), ("DF2_NKV", f"{nkv}u"), ("DF2_BLOCK_SZ", f"{int(block)}u")]
            cdefs = []
        ct_dm = [nt_h, B, nt_m] + acc_
        pd_a = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_append_batch_dm.cpp",
                                      source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=crs_a, compile_time_args=[0] + ct_dm,
                                      runtime_args=rr_app, common_runtime_args=cr_a,
                                      defines=adefs, config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_append_batch_dm.cpp",
                                      source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=crs_a, compile_time_args=[1] + ct_dm,
                                      runtime_args=rr_app, common_runtime_args=cr_a,
                                      defines=adefs, config=ttnn.WriterConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_qkv_rope_batch_compute.cpp",
                                      source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=crs_a, compile_time_args=[self._eps_bits, n_k, nt_m],
                                      runtime_args=rr_app_c, defines=cdefs, config=self._cc_qkv),
            ],
            semaphores=[], cbs=cbs_a,
        )
        ttnn.generic_op(io_a + [t for pair in kv_buf for t in pair], pd_a)
        del kv_all

    def _qkv_rope_batch(self, qkv, cos_b, sin_b, qn, kn, k_buf, v_buf, B, block=8, q_mc=None):
        nt_m = (B * block) // 32
        nt_h = (int(k_buf.shape[2]) + 31) // 32
        nh, nkv = self.nh_loc, self.nkv_loc
        mc_q = q_mc if q_mc is not None else DRAM
        q_dr = ttnn.allocate_tensor_on_device(ttnn.Shape([B, nh, block, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc_q)
        io = [qkv, cos_b, sin_b, qn, kn, q_dr, k_buf, v_buf]
        acc = [v for t in io for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [t.buffer_address() for t in io]
        g = self.dev.compute_with_storage_grid_size()
        max_c = g.x * g.y
        tm_par = min(nt_m, max_c // self._nc_qkv) if (self._fast_v2 and nt_m > 1 and max_c >= 2 * self._nc_qkv) else 1
        if tm_par > 1:
            for d_ in range(tm_par, 0, -1):
                if nt_m % d_ == 0:
                    tm_par = d_
                    break
            cfg_q = self._qkv_v2_cache.get((tm_par, nt_m))
            if cfg_q is None:
                n_tot = tm_par * self._nc_qkv
                cores_q = [ttnn.CoreCoord(k % g.x, k // g.x) for k in range(n_tot)]
                crs_q = ttnn.num_cores_to_corerangeset(n_tot, g, True)
                tm_per = nt_m // tm_par
                rr_q = ttnn.RuntimeArgs()
                rr_qc = ttnn.RuntimeArgs()
                for p_ in range(tm_par):
                    tm0 = p_ * tm_per
                    for i in range(self._nc_qkv):
                        c = cores_q[p_ * self._nc_qkv + i]
                        rr_q[c.x][c.y] = [i, tm0, tm_per]
                        rr_qc[c.x][c.y] = [i, tm_per]
                cb_q = lambda crs_, idx_, n_, fmt_, pg_: ttnn.CBDescriptor(  # noqa: E731
                    total_size=pg_ * n_, core_ranges=crs_,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx_, data_format=fmt_, page_size=pg_)],
                )
                cbs_q = [
                    cb_q(crs_q, 0, 8, ttnn.bfloat16, 2048), cb_q(crs_q, 1, 8, ttnn.bfloat16, 2048),
                    cb_q(crs_q, 2, 8, ttnn.bfloat16, 2048), cb_q(crs_q, 3, 4, ttnn.bfloat16, 2048),
                    cb_q(crs_q, 4, 1, ttnn.bfloat16, 2048), cb_q(crs_q, 5, 8, ttnn.bfloat16, 2048),
                    cb_q(crs_q, 6, 4, ttnn.bfloat16, 2048),
                    cb_q(crs_q, 12, 4, ttnn.float32, 4096), cb_q(crs_q, 13, 1, ttnn.float32, 4096),
                    cb_q(crs_q, 14, 4, ttnn.float32, 4096), cb_q(crs_q, 15, 4, ttnn.float32, 4096),
                    cb_q(crs_q, 16, 8, ttnn.bfloat16, 2048), cb_q(crs_q, 17, 4, ttnn.float32, 4096),
                    cb_q(crs_q, 18, 4, ttnn.float32, 4096),
                ]
                cfg_q = (crs_q, rr_q, rr_qc, cbs_q)
                self._qkv_v2_cache[(tm_par, nt_m)] = cfg_q
            crs_q, rr_q, rr_qc, cbs_q = cfg_q
            qdefs = [("DF2_BLOCK_SZ", f"{int(block)}u"), ("DF2_NH", f"{nh}u"), ("DF2_NKV", f"{nkv}u"), ("DF2_QKV_TM_PAR", "1")]
            cdefs = [("DF2_QKV_TM_PAR", "1")]
        else:
            crs_q, rr_q, rr_qc, cbs_q = self._crs_qkv, self._rr_qkv, self._rr_qkv, self._cbs_qkv
            qdefs = [("DF2_BLOCK_SZ", f"{int(block)}u"), ("DF2_NH", f"{nh}u"), ("DF2_NKV", f"{nkv}u")]
            cdefs = []
        pd = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_qkv_rope_batch_dm.cpp",
                                      source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=crs_q, compile_time_args=[0, nt_h, nt_m] + acc,
                                      runtime_args=rr_q, common_runtime_args=cra,
                                      config=ttnn.ReaderConfigDescriptor(), defines=qdefs),
                ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_qkv_rope_batch_dm.cpp",
                                      source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=crs_q, compile_time_args=[1, nt_h, nt_m] + acc,
                                      runtime_args=rr_q, common_runtime_args=cra,
                                      config=ttnn.WriterConfigDescriptor(), defines=qdefs),
                ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_qkv_rope_batch_compute.cpp",
                                      source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=crs_q, compile_time_args=[self._eps_bits, nh + nkv, nt_m],
                                      runtime_args=rr_qc, defines=cdefs, config=self._cc_qkv),
            ],
            semaphores=[], cbs=cbs_q,
        )
        ttnn.generic_op(io, pd)
        return q_dr

    def _attn_pack(self, oc_dr, B, out_mc=None, block=8):
        M = B * block
        nt_m = M // 32
        nh = self.nh_loc
        mc = out_mc if out_mc is not None else L1
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, nh * HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc)
        acc = [v for t in (oc_dr, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        if self._fast_v2:
            g = self.dev.compute_with_storage_grid_size()
            nc_p = min(g.x * g.y, nt_m * nh * 4)
            cfg_p = self._pack_v2_cache.get(nc_p)
            if cfg_p is None:
                cores_p = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc_p)]
                crs_p = ttnn.num_cores_to_corerangeset(nc_p, g, True)
                rr_p = ttnn.RuntimeArgs()
                for i, c in enumerate(cores_p):
                    rr_p[c.x][c.y] = [i]
                cbs_p = [ttnn.CBDescriptor(
                    total_size=2 * 2048, core_ranges=crs_p,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
                )]
                cfg_p = (crs_p, rr_p, cbs_p)
                self._pack_v2_cache[nc_p] = cfg_p
            crs_p, rr_p, cbs_p = cfg_p
            pd = ttnn.ProgramDescriptor(
                kernels=[ttnn.KernelDescriptor(
                    kernel_source=f"{KDIR}/df2_attn_pack_batch_dm.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs_p, compile_time_args=[nt_m] + acc,
                    runtime_args=rr_p, common_runtime_args=[oc_dr.buffer_address(), out.buffer_address()],
                    config=ttnn.ReaderConfigDescriptor(),
                    defines=[("DF2_BLOCK_SZ", f"{int(block)}u"), ("DF2_NH", f"{nh}u"), ("DF2_NC_PACK", f"{nc_p}u")],
                )],
                semaphores=[], cbs=cbs_p,
            )
            ttnn.generic_op([oc_dr, out], pd)
            return out
        pd = ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/df2_attn_pack_dm.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._crs_pack, compile_time_args=[nt_m] + acc,
                runtime_args=self._rr_pack, common_runtime_args=[oc_dr.buffer_address(), out.buffer_address()],
                config=ttnn.ReaderConfigDescriptor(),
                defines=[("DF2_BLOCK_SZ", f"{int(block)}u"), ("DF2_NH", f"{nh}u"), ("DF2_NC_PACK", f"{self._nc_pack}u")],
            )],
            semaphores=[], cbs=self._cbs_pack,
        )
        ttnn.generic_op([oc_dr, out], pd)
        return out

    def _call_ag4(self, x, M: int):
        if (not self._ag4_l1) or (M > 128) or (self._ag4 is None):
            return self._ag4(x)
        key = (M, int(x.shape[3]), str(x.dtype))
        pair = self._ag4_l1_slots.get(key)
        if pair is None:
            z = torch.zeros(1, 4, M, int(x.shape[3]), dtype=torch.bfloat16)
            rep = ttnn.ReplicateTensorToMesh(self.dev)
            pair = [
                ttnn.from_torch(z, dtype=x.dtype, layout=ttnn.TILE_LAYOUT, device=self.dev,
                                memory_config=L1, mesh_mapper=rep),
                ttnn.from_torch(z, dtype=x.dtype, layout=ttnn.TILE_LAYOUT, device=self.dev,
                                memory_config=L1, mesh_mapper=rep),
            ]
            self._ag4_l1_slots[key] = pair
        prev = self._ag4._slots.get(key)
        self._ag4._slots[key] = pair
        try:
            return self._ag4(x)
        finally:
            if prev is None:
                self._ag4._slots.pop(key, None)
            else:
                self._ag4._slots[key] = prev

    def _sdpa_batch_v2(self, q_dr, k_ctx, v_ctx, ls_src, ls_row: int, ls_page_b: int, B: int, block: int = 8, maxc: int = 512, out_mc=None):
        """GQA-packed custom batched DFlash2 SDPA (HiFi2 FP32 DEST) + dynamic L_b early-stop + fused _attn_pack!"""
        M = B * block
        nh, nkv = self.nh_loc, self.nkv_loc
        G = nh // nkv
        assert HD == 128 and G * block <= 32 and M % 32 == 0, (nh, nkv, block, HD)
        nt_h = (int(k_ctx.shape[2]) + 31) // 32
        mc = out_mc if out_mc is not None else L1
        out_flat = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, nh * HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc)

        n_work = B * nkv
        g = self.dev.compute_with_storage_grid_size()
        nc = min(g.x * g.y, n_work)
        key = (B, nkv, nc)
        cfg = self._sdpa_v2_cache.get(key)
        if cfg is None:
            cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
            crs = ttnn.num_cores_to_corerangeset(nc, g, True)
            rr_dm = ttnn.RuntimeArgs()
            rr_cmp = ttnn.RuntimeArgs()
            for i, c in enumerate(cores):
                n_it = ((n_work - 1 - i) // nc) + 1
                rr_dm[c.x][c.y] = [i]
                rr_cmp[c.x][c.y] = [n_it]
            cb_s = lambda idx, n, fmt=ttnn.bfloat16, pg=2048: ttnn.CBDescriptor(  # noqa: E731
                total_size=pg * n, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=pg)],
            )
            cbs = [
                cb_s(0, 4),                   # cb_q
                cb_s(1, 4),                   # cb_q_sc
                cb_s(2, 16),                  # cb_k (2x 8 tiles)
                cb_s(3, 16),                  # cb_v (2x 8 tiles)
                cb_s(4, 4),                   # cb_mask (2x 2 tiles)
                cb_s(5, 1),                   # cb_zero
                cb_s(6, 2, ttnn.uint32, 64),  # cb_ctl
                cb_s(7, 2, ttnn.uint32, 64),  # cb_meta
                cb_s(8, 1, ttnn.uint32, 128), # cb_ls
                cb_s(16, 2),                  # cb_p
                cb_s(17, 1),                  # cb_m0
                cb_s(18, 1),                  # cb_m1
                cb_s(19, 1),                  # cb_l0
                cb_s(20, 1),                  # cb_l1
                cb_s(21, 1),                  # cb_alpha
                cb_s(22, 4),                  # cb_o0
                cb_s(23, 4),                  # cb_o1
                cb_s(24, 4),                  # cb_out
            ]
            cfg = (crs, rr_dm, rr_cmp, cbs)
            self._sdpa_v2_cache[key] = cfg
        crs, rr_dm, rr_cmp, cbs = cfg

        io = [q_dr, k_ctx, v_ctx, ls_src, out_flat]
        acc = [v for t in io for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [t.buffer_address() for t in io]
        ct_base = [int(B), int(nh), int(nkv), int(block), int(maxc), int(nt_h), 1 if IS_CAUSAL else 0, int(nc), int(ls_row), int(ls_page_b)]
        pd = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=f"{KDIR}/df2_sdpa_batch_dm.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs, compile_time_args=[0] + ct_base + acc,
                    runtime_args=rr_dm, common_runtime_args=cra, config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=f"{KDIR}/df2_sdpa_batch_dm.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs, compile_time_args=[1] + ct_base + acc,
                    runtime_args=rr_dm, common_runtime_args=cra, config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=f"{KDIR}/df2_sdpa_batch_compute.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs, compile_time_args=[int(self._scale_bits)],
                    runtime_args=rr_cmp, config=self._sdpa_v2_cc,
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        ttnn.generic_op(io, pd)
        return out_flat

    def close(self):
        if getattr(self, "_ag4_l1_slots", None):
            for pair in self._ag4_l1_slots.values():
                for t in pair:
                    try:
                        ttnn.deallocate(t, force=True)
                    except Exception:
                        pass
            self._ag4_l1_slots.clear()
        if getattr(self, "gconv", None) is not None:
            self.gconv.close()

    def block_fwd(self, emb_in, kv_ctx, cos_b, sin_b, mask_b, B, block=8, ls_src=None, ls_row=0, ls_page_b=256, maxc=None):
        """5-layer batched DFlash2 forward: emb_in [1,1,B*block,H] -> hid [1,1,B*block,H]."""
        M = B * block
        assert M % 32 == 0 and int(emb_in.shape[2]) == M
        use_fuse = self._fuse or (os.environ.get("Q4_DF2_BATCH_FUSE", "0") == "1")
        use_gconv_fast = use_fuse or self._gconv_fast
        use_v2 = self._fast_v2
        imc = L1 if (M <= 64 or self._draft_l1 or (use_fuse and M <= 128)) else DRAM
        sdpa_mc = L1 if ((use_fuse or (use_v2 and self._draft_l1)) and B * self.nh_loc <= 256) else DRAM
        use_sdpa_v2 = (
            self._sdpa_v2
            and (ls_src is not None)
            and ((self.nh_loc // self.nkv_loc) * block <= 32)
            and (HD == 128)
        )
        eff_maxc = int(maxc) if maxc is not None else (int(kv_ctx[0][0].shape[2]) - block)
        residual = emb_in
        if self._gconv_rmsn:
            # Allocate fused RingAG4 L1 ping-pong buffers transiently inside block_fwd and deallocate before _run_df2_lmh
            # so M=256 df2_lmh (MT=8) sees 0 extra persistent L1 footprint (reclaims 96 KB/core!).
            ag4_outs = None
            if self._gconv_rmsn_ag4:
                use_ag4_l1 = (M <= 256) and (os.environ.get("Q4_DF2_FUSE_AG4_L1", "1") == "1")
                mc_ag4 = L1 if use_ag4_l1 else DRAM
                ag4_outs = [
                    ttnn.allocate_tensor_on_device(ttnn.Shape([1, 4, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc_ag4),
                    ttnn.allocate_tensor_on_device(ttnn.Shape([1, 4, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc_ag4),
                ]
            try:
                h = self.gconv.rmsn80(residual, self.layers[0]["in_norm"], out_mc=imc)
                for i, lay in enumerate(self.layers):
                    k_ctx, v_ctx = kv_ctx[i]
                    proj = lay["akp"](h, out_mc=imc)
                    h_attn = self.gconv(h, proj, lay["ab0"], side=0, out_mc=imc, block=block, fast=use_gconv_fast, v2=use_v2)
                    qkv = lay["qkv"](h_attn, out_mc=imc)
                    del h_attn, h

                    q_dr = self._qkv_rope_batch(qkv, cos_b, sin_b, lay["qn"], lay["kn"], k_ctx, v_ctx, B, block=block, q_mc=sdpa_mc)
                    del qkv
                    if use_sdpa_v2:
                        oc_flat = self._sdpa_batch_v2(
                            q_dr, k_ctx, v_ctx, ls_src, ls_row, ls_page_b, B, block=block, maxc=eff_maxc, out_mc=imc,
                        )
                        del q_dr
                    else:
                        oc_dr = ttnn.transformer.scaled_dot_product_attention(
                            q_dr, k_ctx, v_ctx, attn_mask=mask_b, is_causal=False, scale=SCALE,
                            program_config=self._sdpa_pcfg, compute_kernel_config=self.ckc, memory_config=sdpa_mc,
                        )
                        del q_dr
                        oc_flat = self._attn_pack(oc_dr, B, out_mc=imc, block=block)
                        del oc_dr
                    attn = lay["o"](oc_flat, out_mc=imc)
                    del oc_flat
                    if self._gconv_rmsn_ag4:
                        h, res_new = self.gconv.gconv_rmsn(
                            attn, proj, lay["ab1"], lay["post_norm"], side=1, res=residual, write_res=True,
                            out_mc=imc, block=block, sum_nd=4, ag4=self._ag4, ag4_outs=ag4_outs,
                        )
                        del attn, proj
                    elif self.tp4:
                        attn_ag = self._call_ag4(attn, M)
                        del attn
                        h, res_new = self.gconv.gconv_rmsn(
                            attn_ag, proj, lay["ab1"], lay["post_norm"], side=1, res=residual, write_res=True,
                            out_mc=imc, block=block, sum_nd=4, ag4=None,
                        )
                        del attn_ag, proj
                    else:
                        h, res_new = self.gconv.gconv_rmsn(
                            attn, proj, lay["ab1"], lay["post_norm"], side=1, res=residual, write_res=True,
                            out_mc=imc, block=block, sum_nd=1, ag4=None,
                        )
                        del attn, proj
                    if i > 0:
                        del residual
                    residual = res_new

                    mproj = lay["mkp"](h, out_mc=imc)
                    h_mlp = self.gconv(h, mproj, lay["mb0"], side=0, out_mc=imc, block=block, fast=use_gconv_fast, v2=use_v2)
                    if lay["gu"] is not None:
                        gu = lay["gu"](h_mlp, out_mc=imc)
                        act = self.gconv.swiglu(gu, out_mc=imc)
                        del gu
                        mlp = lay["down"](act, out_mc=imc)
                        del h, h_mlp, act
                    else:
                        g = lay["gate"](h_mlp, out_mc=imc)
                        u = lay["up"](h_mlp, out_mc=imc)
                        mlp = lay["down"](ttnn.multiply(g, u, memory_config=imc), out_mc=imc)
                        del h, h_mlp, g, u
                    next_nw = self.layers[i + 1]["in_norm"] if (i + 1 < NL) else self.fn
                    need_res = (i + 1 < NL)
                    if self._gconv_rmsn_ag4:
                        h, res_new = self.gconv.gconv_rmsn(
                            mlp, mproj, lay["mb1"], next_nw, side=1, res=residual, write_res=need_res,
                            out_mc=imc, block=block, sum_nd=4, ag4=self._ag4, ag4_outs=ag4_outs,
                        )
                        del mlp, mproj, residual
                    elif self.tp4:
                        mlp_ag = self._call_ag4(mlp, M)
                        del mlp
                        h, res_new = self.gconv.gconv_rmsn(
                            mlp_ag, mproj, lay["mb1"], next_nw, side=1, res=residual, write_res=need_res,
                            out_mc=imc, block=block, sum_nd=4, ag4=None,
                        )
                        del mlp_ag, mproj, residual
                    else:
                        h, res_new = self.gconv.gconv_rmsn(
                            mlp, mproj, lay["mb1"], next_nw, side=1, res=residual, write_res=need_res,
                            out_mc=imc, block=block, sum_nd=1, ag4=None,
                        )
                        del mlp, mproj, residual
                    residual = res_new
                return h
            finally:
                if ag4_outs is not None:
                    for _ot in ag4_outs:
                        ttnn.deallocate(_ot, force=True)
        for i, lay in enumerate(self.layers):
            k_ctx, v_ctx = kv_ctx[i]
            h = _batch_rmsn(residual, epsilon=EPS, weight=lay["in_norm"], memory_config=imc)
            proj = lay["akp"](h, out_mc=imc)
            h_attn = self.gconv(h, proj, lay["ab0"], side=0, out_mc=imc, block=block, fast=use_gconv_fast, v2=use_v2)
            qkv = lay["qkv"](h_attn, out_mc=imc)
            del h_attn, h

            q_dr = self._qkv_rope_batch(qkv, cos_b, sin_b, lay["qn"], lay["kn"], k_ctx, v_ctx, B, block=block, q_mc=sdpa_mc)
            del qkv
            if use_sdpa_v2:
                oc_flat = self._sdpa_batch_v2(
                    q_dr, k_ctx, v_ctx, ls_src, ls_row, ls_page_b, B, block=block, maxc=eff_maxc, out_mc=imc,
                )
                del q_dr
            else:
                oc_dr = ttnn.transformer.scaled_dot_product_attention(
                    q_dr, k_ctx, v_ctx, attn_mask=mask_b, is_causal=False, scale=SCALE,
                    program_config=self._sdpa_pcfg, compute_kernel_config=self.ckc, memory_config=sdpa_mc,
                )
                del q_dr
                oc_flat = self._attn_pack(oc_dr, B, out_mc=imc, block=block)
                del oc_dr
            attn = lay["o"](oc_flat, out_mc=imc)
            del oc_flat
            if self.tp4:
                attn_ag = self._call_ag4(attn, M)
                del attn
                residual = self.gconv(attn_ag, proj, lay["ab1"], side=1, res=residual, out_mc=imc, block=block, sum_nd=4, fast=use_gconv_fast, v2=use_v2)
                del attn_ag, proj
            else:
                residual = self.gconv(attn, proj, lay["ab1"], side=1, res=residual, out_mc=imc, block=block, fast=use_gconv_fast, v2=use_v2)
                del attn, proj

            h = _batch_rmsn(residual, epsilon=EPS, weight=lay["post_norm"], memory_config=imc)
            mproj = lay["mkp"](h, out_mc=imc)
            h_mlp = self.gconv(h, mproj, lay["mb0"], side=0, out_mc=imc, block=block, fast=use_gconv_fast, v2=use_v2)
            if lay["gu"] is not None:
                gu = lay["gu"](h_mlp, out_mc=imc)
                act = self.gconv.swiglu(gu, out_mc=imc)
                del gu
                mlp = lay["down"](act, out_mc=imc)
                del h, h_mlp, act
            else:
                g = lay["gate"](h_mlp, out_mc=imc)
                u = lay["up"](h_mlp, out_mc=imc)
                mlp = lay["down"](ttnn.multiply(g, u, memory_config=imc), out_mc=imc)
                del h, h_mlp, g, u
            if self.tp4:
                mlp_ag = self._call_ag4(mlp, M)
                del mlp
                residual = self.gconv(mlp_ag, mproj, lay["mb1"], side=1, res=residual, out_mc=imc, block=block, sum_nd=4, fast=use_gconv_fast, v2=use_v2)
                del mlp_ag, mproj
            else:
                residual = self.gconv(mlp, mproj, lay["mb1"], side=1, res=residual, out_mc=imc, block=block, fast=use_gconv_fast, v2=use_v2)
                del mlp, mproj
        return _batch_rmsn(residual, epsilon=EPS, weight=self.fn, memory_config=imc)


class FastDFlash2BatchRunner:
    """Traced batched DFlash2 drafter for B in {2, 4, 8, 12, 16, 32} (B=2 padded in nt_m=1)."""

    def __init__(self, dev, lmh, vocab_real, B=4, ckpt_path="/models/df2/model.safetensors",
                 maxc=512, wdtype="bf8", hifi=2, af=None, block=8, mc=None, dft_shared=None, emb_dev=None):
        assert block in (2, 4, 8) and B in (2, 4, 8, 12, 16, 20, 24, 28, 32) and maxc % 32 == 0 and ((4 if B == 2 else B) * block) % 32 == 0, (B, block, maxc)
        self.dev = dev
        self.mc = mc
        self.nd = dev.get_num_devices()
        self.lmh = lmh
        self.vocab_real = vocab_real
        self.B_real = B
        self.B = 4 if B == 2 else B
        self.block = int(block)
        self.M = self.B * self.block
        self.nt_m = self.M // 32
        self.maxc = maxc
        self.TA = maxc + self.block
        self.nt_ta = (self.TA + 31) // 32
        self.af = af if af is not None else 88
        assert self.af <= 88, f"INK_LMH_AF must be <= 88, got {self.af}"
        self.dft = dft_shared if dft_shared is not None else FastDFlash2Batch(dev, ckpt_path=ckpt_path, wdtype=wdtype, hifi=hifi, mc=mc)
        self._owns_dft = (dft_shared is None)

        sd = self.dft.sd
        self.pred_cb = sd["candidate_selector.predecessor_codebook"].to(torch.bfloat16)
        self.succ_cb = sd["candidate_selector.successor_codebook"].to(torch.bfloat16)
        self._pred_u16 = self.pred_cb.view(torch.uint16).numpy()
        self._succ_u16 = self.succ_cb.view(torch.uint16).numpy()
        self.proj_w_t = sd["candidate_selector.hidden_projection.weight"].float().T.contiguous()
        self._proj_lin = DraftLinBatch(dev, self.proj_w_t, self.dft.ckc, wdtype=ttnn.bfloat16, bw=8)
        self.hproj_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.M, int(self.proj_w_t.shape[1])]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, DRAM,
        )
        self._hproj_c0 = ttnn.get_device_tensors(self.hproj_out)[0]

        self._rep = ttnn.ReplicateTensorToMesh(dev)
        self._sh0 = ttnn.ShardTensorToMesh(dev, dim=0) if self.dft.tp4 else None
        self.cos_tab, self.sin_tab = df2_cos_sin(torch.arange(maxc + 64))
        nkv_buf = self.dft.nkv_loc
        self.kv_buf = [
            (ttnn.allocate_tensor_on_device(ttnn.Shape([self.B, nkv_buf, self.TA, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM),
             ttnn.allocate_tensor_on_device(ttnn.Shape([self.B, nkv_buf, self.TA, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM))
            for _ in range(NL)
        ]
        self._fuse = (os.environ.get("Q4_DF2_BATCH_FUSE", "0") == "1") or getattr(self.dft, "_fuse", False)
        self._fast_v3 = (os.environ.get("Q4_DF2_BATCH_FAST_V3", "0") == "1") or getattr(self.dft, "_fast_v3", False)
        self._fast_v2 = (os.environ.get("Q4_DF2_BATCH_FAST_V2", "0") == "1") or getattr(self.dft, "_fast_v2", False) or self._fast_v3
        _v3_max_m = 256 if self._fast_v3 else 128
        _prep_mc = L1 if ((self._fuse and self.M <= 128) or (self._fast_v2 and self.dft._draft_l1 and self.M <= _v3_max_m)) else DRAM
        self.emb_d = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, _prep_mc)
        self.cos_b = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, _prep_mc)
        self.sin_b = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, _prep_mc)
        self.mask_d = ttnn.allocate_tensor_on_device(ttnn.Shape([self.B, 1, self.block, self.TA]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)

        # On-device prep buffers (+ optional Q4_DF2_COALESCE_PREP=1 packing Ls+anchors into row B of _anc_rm!)
        RM = ttnn.ROW_MAJOR_LAYOUT
        self._fast_io = os.environ.get("Q4_DF2_BATCH_FAST_IO", "0") == "1"
        self._dev_emb = os.environ.get("Q4_DF2_BATCH_DEV_EMB", "1") == "1"
        self._dev_emb_traced = False
        self._async_commit = os.environ.get("Q4_ASYNC_COMMIT", "0") == "1"
        self._coalesce_prep = (os.environ.get("Q4_DF2_COALESCE_PREP", "0") == "1") and (not self._dev_emb)
        anc_rows = self.B + 1 if self._coalesce_prep else self.B
        self._anc_rm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, anc_rows, H]), ttnn.bfloat16, RM, dev, DRAM)
        self._msk_rm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, RM, dev, DRAM)
        self._ls_d = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 64]), ttnn.uint32, RM, dev, DRAM)
        self._anc_h = torch.zeros(1, 1, anc_rows, H, dtype=torch.bfloat16)
        self._ls_h = torch.zeros(1, 1, 1, 64, dtype=torch.int32)
        self._anc_u16 = self._anc_h[0, 0, :self.B].view(torch.uint16).numpy() if self._fast_io else None
        self._anc_mt = None  # ttnn.from_torch copies host bytes; build fresh per step
        self._ls_mt = None
        self._skip_mask = (os.environ.get("Q4_DF2_SKIP_MASK", "1") == "1")
        # R2-4c (Q4_DF2_LS_C0_BCAST=1, default OFF): Card-0-only borrowed 256B H2D + in-trace bcast4_rm!
        self._ls_c0_bcast = (
            (os.environ.get("Q4_DF2_LS_C0_BCAST", "0") == "1")
            and (self.nd == 4)
            and (self.dft._ag4 is not None)
            and (not self._coalesce_prep)
        )
        self._ls_cq1 = (os.environ.get("Q4_DF2_LS_CQ1", "0") == "1") and self._ls_c0_bcast
        if self._ls_cq1:
            _fn_ncq = getattr(dev, "num_hw_cqs", None)
            if _fn_ncq is not None:
                try:
                    _ncq = int(_fn_ncq()) if callable(_fn_ncq) else int(_fn_ncq)
                except Exception:
                    _ncq = int(os.environ.get("FLASH_NCQ", "1"))
            else:
                _ncq = int(os.environ.get("FLASH_NCQ", "1"))
            if _ncq < 2:
                self._ls_cq1 = False
        self._ls_d_c0 = None
        self._ls_h_c0 = None
        self._ls_c0_mapper = None
        self._ls_mt_c0 = None
        self._ls_c0_borrowed = False
        if self._ls_c0_bcast:
            # Use bfloat16 [1,1,1,128] (exact 256B view of _ls_h) so ttnn.from_torch borrows host memory zero-copy!
            self._ls_d_c0 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 128]), ttnn.bfloat16, RM, dev, DRAM)
            self._ls_h_c0 = self._ls_h.view(torch.bfloat16).reshape(1, 1, 1, 128)
            self._ls_c0_mapper = ttnn.create_mesh_mapper(
                dev,
                ttnn.MeshMapperConfig(
                    [ttnn.PlacementReplicate(), ttnn.PlacementReplicate()],
                    mesh_shape_override=ttnn.MeshShape(1, 1),
                ),
            )
            self._ls_mt_c0 = ttnn.from_torch(
                self._ls_h_c0, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._ls_c0_mapper
            )
            self._ls_h[0, 0, 0, 0] = 0x12345678
            try:
                _chk_ls = ttnn.to_torch(ttnn.get_device_tensors(self._ls_mt_c0)[0]).view(torch.int32)
                self._ls_c0_borrowed = (int(_chk_ls.reshape(-1)[0]) == 0x12345678)
            except Exception:
                self._ls_c0_borrowed = False
            self._ls_h.zero_()
        self._emb_u16_cache = None
        self._emb_dev = emb_dev if (self._dev_emb and emb_dev is not None) else None
        self._msk_loaded = False
        self._ctab_d = ttnn.from_torch(self.cos_tab.contiguous(), dtype=ttnn.bfloat16, layout=RM,
                                       device=dev, memory_config=DRAM, mesh_mapper=self._rep)
        self._stab_d = ttnn.from_torch(self.sin_tab.contiguous(), dtype=ttnn.bfloat16, layout=RM,
                                       device=dev, memory_config=DRAM, mesh_mapper=self._rep)
        g = dev.compute_with_storage_grid_size()
        self._prep_cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(HT)]
        self._prep_crs = ttnn.num_cores_to_corerangeset(HT, g, True)
        self._prep_rr = ttnn.RuntimeArgs()
        for i, c in enumerate(self._prep_cores):
            self._prep_rr[c.x][c.y] = [i]
        self._prep_cbs = [ttnn.CBDescriptor(
            total_size=4 * 2048, core_ranges=self._prep_crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        )]

        # C3-1 opt-in Q4_DF2_LMH_MT=2|4|8 (default OFF): single/2-pass compact-row (r%block!=0) df2_lmh!
        _lmh_mt_req = int(os.environ.get("Q4_DF2_LMH_MT", "0") or "0")
        self._use_df2_lmh = (_lmh_mt_req in (2, 4, 8)) and (self.nt_m in (2, 4, 6, 8)) and (self.lmh.KT % 8 == 0)
        self._lmh_compact_rows = self._use_df2_lmh
        if self._use_df2_lmh:
            if self.nt_m == 2:
                self._lmh_groups = [2]
            elif _lmh_mt_req == 2:
                self._lmh_groups = [2] * (self.nt_m // 2)
            elif self.nt_m == 6:
                self._lmh_groups = [4, 2]
            elif _lmh_mt_req == 8 and self.nt_m == 8:
                self._lmh_groups = [8]
            elif self.nt_m == 8:
                self._lmh_groups = [4, 4]
            else:
                self._lmh_groups = [4]
            self._r_act_pt = (32 // self.block) * (self.block - 1)
            _tk_mc = L1 if ((self._fuse and self.M <= 128) or (self._fast_v2 and self.dft._draft_l1 and self.M <= _v3_max_m)) else DRAM
            self.topk_bufs = [
                ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self._r_act_pt * gm, 32]), ttnn.uint32, RM, dev, _tk_mc)
                for gm in self._lmh_groups
            ]
            self._df2_lmh_tree_g = int(os.environ.get("Q4_DF2_LMH_TREE_G", "2") or "2")
            self._df2_lmh_cxy = []
            for c_ in self.lmh.cores:
                pc_ = dev.worker_core_from_logical_core(c_)
                self._df2_lmh_cxy.append((pc_.x << 16) | pc_.y)
            self._df2_lmh_fid = getattr(ttnn.MathFidelity, os.environ.get("INK_LMH_FID", "LoFi"))
        else:
            # Baseline multi-tile LMH topk groups (each <= 3 tiles so rows <= 96 <= 110 for LMH_TOPK_FAST!)
            self._lmh_groups = {1: [1], 2: [2], 3: [3], 4: [2, 2], 5: [3, 2], 6: [3, 3], 7: [3, 2, 2], 8: [3, 3, 2]}[self.nt_m]
            _tk_mc = L1 if ((self._fuse and self.M <= 128) or (self._fast_v2 and self.dft._draft_l1 and self.M <= _v3_max_m)) else DRAM
            self.topk_bufs = [
                ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32 * gm, 32]), ttnn.uint32, RM, dev, _tk_mc)
                for gm in self._lmh_groups
            ]

        # Coalesced Card-0 D2H via chunked RingAG4.ag_small_rm!
        if self.mc is not None and self.nd == 4:
            self._ag4 = self.mc._get_ring_ag4()
        elif getattr(self.dft, "_ag4", None) is not None:
            self._ag4 = self.dft._ag4
        else:
            self._ag4 = None
        self.topk_ag_buf = None
        self._topk_ag_c0 = None
        self._tk_rows_total = (self.B * (self.block - 1)) if self._lmh_compact_rows else self.M
        if self._ag4 is not None:
            self.topk_ag_buf = self._ag4.alloc_small_out_l1(dev, self._tk_rows_total, 32, dtype=ttnn.uint32)
            self._topk_ag_c0 = ttnn.get_device_tensors(self.topk_ag_buf)[0]

        # C3-2 opt-in Q4_DF2_DEV_WALK=1 (default OFF): B-core on-device 4-way merge + HiFi4 lattice walk -> 1KB L1 D2H!
        self._dev_walk = (os.environ.get("Q4_DF2_DEV_WALK", "0") == "1") and (self._ag4 is not None)
        self._pred_cb_d = None
        self._succ_cb_d = None
        self._walk_toks_d = None
        self._walk_toks_c0 = None
        if self._dev_walk:
            self._pred_cb_d = ttnn.from_torch(
                self.pred_cb.contiguous(), dtype=ttnn.bfloat16, layout=RM,
                device=dev, memory_config=DRAM, mesh_mapper=self._rep,
            )
            self._succ_cb_d = ttnn.from_torch(
                self.succ_cb.contiguous(), dtype=ttnn.bfloat16, layout=RM,
                device=dev, memory_config=DRAM, mesh_mapper=self._rep,
            )
            c0_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
            mc_c0 = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                ttnn.ShardSpec(c0_crs, (1, 256), ttnn.ShardOrientation.ROW_MAJOR),
            )
            self._walk_toks_d = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 256]), ttnn.uint32, RM, dev, mc_c0)
            self._walk_toks_c0 = ttnn.get_device_tensors(self._walk_toks_d)[0]
            self._walk_cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(self.B)]
            self._walk_crs = ttnn.num_cores_to_corerangeset(self.B, g, True)
            self._walk_rr = ttnn.RuntimeArgs()
            for i, c in enumerate(self._walk_cores):
                self._walk_rr[c.x][c.y] = [i]
            self._walk_c0_phys = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
            cb_w = lambda idx, n, fmt, pg: ttnn.CBDescriptor(  # noqa: E731
                total_size=pg * n, core_ranges=self._walk_crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=pg)],
            )
            self._walk_cbs = [
                cb_w(0, 8, ttnn.bfloat16, 2048),    # cb_p
                cb_w(1, 8, ttnn.bfloat16, 2048),    # cb_h
                cb_w(2, 16, ttnn.bfloat16, 2048),   # cb_s (double-buffered 8 tiles)
                cb_w(3, 8, ttnn.float32, 4096),     # cb_ph (fp32!)
                cb_w(4, 1, ttnn.uint32, 32768),     # cb_scr
                cb_w(16, 2, ttnn.bfloat16, 2048),   # cb_ed (hardware RNE bf16!)
            ]
            self._walk_sems = [
                ttnn.SemaphoreDescriptor(id=0, core_ranges=self._walk_crs, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=self._walk_crs, initial_value=0),
            ]
            self._walk_cc = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False,
            )

        self._pack_d2h_en = (
            (os.environ.get("Q4_DF2_BATCH_PACK_D2H", "0") == "1")
            and (self._ag4 is not None)
            and (not self._dev_walk)
            and (int(self.proj_w_t.shape[1]) == 256)
        )
        self._pack_d2h = None
        self._pack_d2h_c0 = None
        self._pack_d2h_l1 = False
        if self._pack_d2h_en:
            self._pack_tk_bytes = self.nd * self._tk_rows_total * 128
            self._pack_tk_u16 = self._pack_tk_bytes // 2
            self._pack_hp_rows = self.B * (self.block - 1)
            self._pack_out_rows = (self._pack_tk_bytes // 512) + self._pack_hp_rows
            self._pack_c0_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
            # Core(0,0) L1 for M<=128 (96 KB, <<1.5 MB L1); DRAM for M=256 so df2_lmh MT=8 keeps full L1 headroom!
            self._pack_d2h_l1 = (self.M <= 128)
            if self._pack_d2h_l1:
                _pk_mc = ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                    ttnn.ShardSpec(self._pack_c0_crs, (self._pack_out_rows, 256), ttnn.ShardOrientation.ROW_MAJOR),
                )
            else:
                _pk_mc = DRAM
            self._pack_d2h = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, self._pack_out_rows, 256]), ttnn.uint16, RM, dev, _pk_mc,
            )
            self._pack_d2h_c0 = ttnn.get_device_tensors(self._pack_d2h)[0]
            self._pack_cbs = [
                ttnn.CBDescriptor(
                    total_size=16 * 2048, core_ranges=self._pack_c0_crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
                ),
                ttnn.CBDescriptor(
                    total_size=2 * 512, core_ranges=self._pack_c0_crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint16, page_size=512)],
                ),
            ]

        self._c_walk = (os.environ.get("Q4_DF2_BATCH_C_WALK", "0") == "1") and (not self._dev_walk)
        self._c_walk_lib = None
        if self._c_walk:
            import ctypes
            from native_ext import ensure_so
            _so = ensure_so("ple_fast.c", "libple_fast.so", cflags=("-pthread",))
            if os.path.isfile(_so):
                libw = ctypes.CDLL(_so)
                libw.fast_walk_hproj.argtypes = [
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
                ]
                self._c_walk_lib = libw
                self._c_walk_out = np.empty((self.B, self.block - 1), dtype=np.int32)
            else:
                self._c_walk = False

        self.app_pos = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 64]), ttnn.uint32, RM, dev, DRAM)
        self._app_pos_h = torch.zeros(1, 1, 1, 64, dtype=torch.int32)
        self._app_pos_mt = None
        self._taps_full = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, maxc, 5 * H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)
        self._cos_c = ttnn.from_torch(self.cos_tab[:maxc].view(1, 1, maxc, HD).contiguous(),
                                      dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
        self._sin_c = ttnn.from_torch(self.sin_tab[:maxc].view(1, 1, maxc, HD).contiguous(),
                                      dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
        self._tid = None
        self._tid_app = None
        print(f"[LEVER DF2_BATCH_DRAFT active] B={B}(pad={self.B}) M={self.M} H={H} NH={self.dft.nh_loc}/{NH} NKV={self.dft.nkv_loc}/{NKV} tp4={int(self.dft.tp4)} fuse={int(self._fuse)} v2={int(self._fast_v2)} v3={int(self._fast_v3)} sdpa_v2={int(self.dft._sdpa_v2)} ag4_l1={int(self.dft._ag4_l1)} sdpa_kc={getattr(self.dft, '_sdpa_kc', 128)} pack_d2h={int(self._pack_d2h_en)} c_walk={int(self._c_walk)} lofi={int(self.dft._batch_lofi)} fast_io={int(self._fast_io)} dev_emb={int(self._dev_emb)}(reuse={int(self._emb_dev is not None)}) async_app={int(self._async_commit)} causal={int(IS_CAUSAL)} lmh_mt={self._lmh_groups} df2_lmh={int(self._use_df2_lmh)} dev_walk={int(self._dev_walk)} coal_prep={int(self._coalesce_prep)} ag4={int(self._ag4 is not None)}", flush=True)

    def _pad_list(self, seq):
        if len(seq) == self.B:
            return list(seq)
        return list(seq) + [seq[0]] * (self.B - len(seq))

    def load_prompt_taps_batch(self, taps_list, Ps):
        """Load B prompt tap tensors [1, 1, P_b, 5*H] (host torch) into kv_buf[0..4]. Fast-paths shared prefix!"""
        taps_p = self._pad_list(taps_list)
        Ps_p = self._pad_list(Ps)
        nkv_buf = self.dft.nkv_loc
        shared = all((taps_p[b] is taps_p[0] and Ps_p[b] == Ps_p[0]) for b in range(1, self.B))
        if shared:
            P = int(Ps_p[0])
            assert P <= self.maxc, (P, self.maxc)
            t_pad = torch.zeros(1, 1, self.maxc, 5 * H, dtype=torch.bfloat16)
            t_pad[:, :, :P] = taps_p[0].to(torch.bfloat16)[:, :, :P]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(t_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self._taps_full
            )
            kvs = self.dft.build_ctx_kv_one(self._taps_full, self._cos_c, self._sin_c)
            for i in range(NL):
                if self.dft.tp4:
                    k_dts = ttnn.get_device_tensors(kvs[i][0])
                    v_dts = ttnn.get_device_tensors(kvs[i][1])
                    k_cards, v_cards = [], []
                    for r in range(self.nd):
                        k_h = torch.zeros(1, nkv_buf, self.TA, HD, dtype=torch.bfloat16)
                        v_h = torch.zeros(1, nkv_buf, self.TA, HD, dtype=torch.bfloat16)
                        k_h[:, :, :self.maxc] = ttnn.to_torch(k_dts[r]).to(torch.bfloat16)[:, :, :self.maxc]
                        v_h[:, :, :self.maxc] = ttnn.to_torch(v_dts[r]).to(torch.bfloat16)[:, :, :self.maxc]
                        k_cards.append(k_h.expand(self.B, nkv_buf, self.TA, HD).contiguous())
                        v_cards.append(v_h.expand(self.B, nkv_buf, self.TA, HD).contiguous())
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(torch.cat(k_cards, dim=0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._sh0),
                        self.kv_buf[i][0],
                    )
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(torch.cat(v_cards, dim=0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._sh0),
                        self.kv_buf[i][1],
                    )
                else:
                    k_h = torch.zeros(1, NKV, self.TA, HD, dtype=torch.bfloat16)
                    v_h = torch.zeros(1, NKV, self.TA, HD, dtype=torch.bfloat16)
                    k_h[:, :, :self.maxc] = ttnn.to_torch(ttnn.get_device_tensors(kvs[i][0])[0]).to(torch.bfloat16)[:, :, :self.maxc]
                    v_h[:, :, :self.maxc] = ttnn.to_torch(ttnn.get_device_tensors(kvs[i][1])[0]).to(torch.bfloat16)[:, :, :self.maxc]
                    k_b = k_h.expand(self.B, NKV, self.TA, HD).contiguous()
                    v_b = v_h.expand(self.B, NKV, self.TA, HD).contiguous()
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(k_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self.kv_buf[i][0])
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(v_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self.kv_buf[i][1])
            del kvs
            ttnn.synchronize_device(self.dev)
            return

        if self.dft.tp4:
            k_layers = [[[] for _ in range(self.nd)] for _ in range(NL)]
            v_layers = [[[] for _ in range(self.nd)] for _ in range(NL)]
            for b, (th, P) in enumerate(zip(taps_p, Ps_p)):
                assert P <= self.maxc, (P, self.maxc)
                t_pad = torch.zeros(1, 1, self.maxc, 5 * H, dtype=torch.bfloat16)
                t_pad[:, :, :P] = th.to(torch.bfloat16)[:, :, :P]
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(t_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self._taps_full
                )
                kvs = self.dft.build_ctx_kv_one(self._taps_full, self._cos_c, self._sin_c)
                for i in range(NL):
                    k_dts = ttnn.get_device_tensors(kvs[i][0])
                    v_dts = ttnn.get_device_tensors(kvs[i][1])
                    for r in range(self.nd):
                        k_h = torch.zeros(1, nkv_buf, self.TA, HD, dtype=torch.bfloat16)
                        v_h = torch.zeros(1, nkv_buf, self.TA, HD, dtype=torch.bfloat16)
                        k_h[:, :, :self.maxc] = ttnn.to_torch(k_dts[r]).to(torch.bfloat16)[:, :, :self.maxc]
                        v_h[:, :, :self.maxc] = ttnn.to_torch(v_dts[r]).to(torch.bfloat16)[:, :, :self.maxc]
                        k_layers[i][r].append(k_h)
                        v_layers[i][r].append(v_h)
                del kvs
            for i in range(NL):
                k_cat = torch.cat([torch.cat(k_layers[i][r], dim=0) for r in range(self.nd)], dim=0).contiguous()
                v_cat = torch.cat([torch.cat(v_layers[i][r], dim=0) for r in range(self.nd)], dim=0).contiguous()
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(k_cat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._sh0),
                    self.kv_buf[i][0],
                )
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(v_cat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._sh0),
                    self.kv_buf[i][1],
                )
            ttnn.synchronize_device(self.dev)
            return

        k_layers = [[] for _ in range(NL)]
        v_layers = [[] for _ in range(NL)]
        for b, (th, P) in enumerate(zip(taps_p, Ps_p)):
            assert P <= self.maxc, (P, self.maxc)
            t_pad = torch.zeros(1, 1, self.maxc, 5 * H, dtype=torch.bfloat16)
            t_pad[:, :, :P] = th.to(torch.bfloat16)[:, :, :P]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(t_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self._taps_full
            )
            kvs = self.dft.build_ctx_kv_one(self._taps_full, self._cos_c, self._sin_c)
            for i in range(NL):
                k_h = torch.zeros(1, NKV, self.TA, HD, dtype=torch.bfloat16)
                v_h = torch.zeros(1, NKV, self.TA, HD, dtype=torch.bfloat16)
                k_h[:, :, :self.maxc] = ttnn.to_torch(ttnn.get_device_tensors(kvs[i][0])[0]).to(torch.bfloat16)[:, :, :self.maxc]
                v_h[:, :, :self.maxc] = ttnn.to_torch(ttnn.get_device_tensors(kvs[i][1])[0]).to(torch.bfloat16)[:, :, :self.maxc]
                k_layers[i].append(k_h)
                v_layers[i].append(v_h)
            del kvs
        for i in range(NL):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(torch.cat(k_layers[i], dim=0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                self.kv_buf[i][0],
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(torch.cat(v_layers[i], dim=0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                self.kv_buf[i][1],
            )
        ttnn.synchronize_device(self.dev)

    def _ensure_dev_emb(self, emb_table, emb_dev=None):
        if (not self._dev_emb) or (self._emb_dev is not None):
            return
        if emb_dev is not None:
            self._emb_dev = emb_dev
            return
        if emb_table is None:
            return
        ckey = (id(self.dev), id(emb_table))
        ed = _DEV_EMB_CACHE.get(ckey)
        if ed is None:
            ed = ttnn.from_torch(
                emb_table.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.dev, memory_config=DRAM, mesh_mapper=self._rep,
            )
            _DEV_EMB_CACHE[ckey] = ed
        self._emb_dev = ed

    def _pack_ls_into_anc(self):
        if self._coalesce_prep:
            self._anc_h[0, 0, self.B, :128].view(self._ls_h.dtype).copy_(self._ls_h[0, 0, 0, :64])

    def _upload_ls(self, cq_id=0):
        if self._ls_c0_bcast:
            ht = (
                self._ls_mt_c0
                if self._ls_c0_borrowed
                else ttnn.from_torch(
                    self._ls_h_c0, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._ls_c0_mapper
                )
            )
            if cq_id == 1 and self._ls_cq1:
                ttnn.copy_host_to_device_tensor(ht, self._ls_d_c0, cq_id=1)
                ev_ls = ttnn.record_event(self.dev, 1)
                ttnn.wait_for_event(0, ev_ls)
            else:
                ttnn.copy_host_to_device_tensor(ht, self._ls_d_c0, cq_id=0)
        else:
            mt_ls = self._ls_mt if self._ls_mt is not None else ttnn.from_torch(
                self._ls_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep
            )
            ttnn.copy_host_to_device_tensor(mt_ls, self._ls_d)

    def _run_prep(self, anc_override=None, dev_emb=False):
        anc_t = anc_override if anc_override is not None else self._anc_rm
        io = [anc_t, self._msk_rm, self._ctab_d, self._stab_d, self._ls_d,
              self.emb_d, self.cos_b, self.sin_b, self.mask_d]
        acc = [v for t in io for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        pdefs = [("DF2_HT", f"{HT}u"), ("DF2_BLOCK_SZ", f"{self.block}u"), ("DF2_IS_CAUSAL", "1u" if IS_CAUSAL else "0u")]
        if self._skip_mask and self.dft._sdpa_v2:
            pdefs.append(("DF2_SKIP_MASK", "1"))
        elif self._fast_v3 and (self.B + 4 * self.nt_m <= HT):
            pdefs.append(("DF2_PREP_V2", "1"))
        if dev_emb:
            pdefs.append(("DF2_DEV_EMB", "1"))
        elif self._coalesce_prep and anc_override is None:
            pdefs.append(("DF2_COALESCE_LS", "1"))
        if self._ls_c0_bcast and (self._ls_d_c0 is not None):
            pdefs.append(("DF2_COPY_LS_C0", "1"))
            c0_ls_addr = self._ls_d_c0.buffer_address()
            rem_ls_addr = self._ls_d.buffer_address()
            cra_base = [t.buffer_address() for t in io]
            mesh_pd = ttnn.MeshProgramDescriptor()
            for r in range(4):
                cra_r = list(cra_base)
                cra_r[4] = c0_ls_addr if r == 0 else rem_ls_addr
                cra_r.append(rem_ls_addr)
                kd = ttnn.KernelDescriptor(
                    kernel_source=f"{KDIR}/df2_prep_batch_dm.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self._prep_crs,
                    compile_time_args=[self.B, self.nt_m, self.maxc, self.nt_ta] + acc,
                    runtime_args=self._prep_rr,
                    common_runtime_args=cra_r,
                    defines=pdefs,
                    config=ttnn.ReaderConfigDescriptor(),
                )
                mc_r = ttnn.MeshCoordinate(0, r)
                mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = ttnn.ProgramDescriptor(
                    kernels=[kd], semaphores=[], cbs=self._prep_cbs
                )
            ttnn.generic_op(io, mesh_pd)
            return
        cra = [t.buffer_address() for t in io]
        kd = ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/df2_prep_batch_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._prep_crs,
            compile_time_args=[self.B, self.nt_m, self.maxc, self.nt_ta] + acc,
            runtime_args=self._prep_rr,
            common_runtime_args=cra,
            defines=pdefs,
            config=ttnn.ReaderConfigDescriptor(),
        )
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=self._prep_cbs))

    def _run_df2_lmh(self, x_in, out_topk, gm: int):
        """C3-1 opt-in single/2-pass compact-row (r%block!=0) multi-tile DFlash2 LMHead Top-16 (gm in {2, 4, 8})."""
        assert gm in (2, 4, 8) and self.af <= 88, (gm, self.af)
        lmh = self.lmh
        v_loc = min(self.vocab_real, lmh.V)
        if gm == 8:
            x_use = ttnn.typecast(x_in, ttnn.bfloat8_b, memory_config=DRAM)
            x_fmt, x_tb = ttnn.bfloat8_b, 1088
        else:
            x_use = x_in
            x_fmt, x_tb = ttnn.bfloat16, 2048

        nc = len(lmh.cores)
        per, ex = divmod(lmh.NT, nc)
        tree_g = self._df2_lmh_tree_g
        nl = (nc + tree_g - 1) // tree_g
        r_act = self._r_act_pt * gm
        max_rpc = (r_act + nc - 1) // nc
        row_b = 128
        stride_b = r_act * row_b
        tk_l1_off = (((tree_g - 1) * stride_b + r_act * row_b + max_rpc * nl * row_b) + 63) & ~63
        mb_off = (tk_l1_off + r_act * row_b + 63) & ~63
        slot_bytes = mb_off + 64
        nn_max = per + (1 if ex > 0 else 0)
        na_min = max((nn_max * self.af + 50) // 100, (nn_max + 1) // 2)
        nb_max = max(2, nn_max - na_min)

        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        n0 = 0
        x_addr, w_addr, a_addr = x_use.buffer_address(), lmh.w.buffer_address(), out_topk.buffer_address()
        for i, c in enumerate(lmh.cores):
            nn = per + (1 if i < ex else 0)
            ln = self.dev.worker_core_from_logical_core(lmh.cores[(i // tree_g) * tree_g])
            rr[c.x][c.y] = [x_addr, w_addr, n0, nn]
            rw[c.x][c.y] = [x_addr, w_addr, n0, nn, a_addr, i, ln.x, ln.y]
            rc[c.x][c.y] = [nn]
            n0 += nn

        acc = [v for t in (x_use, lmh.w, out_topk) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct = [lmh.KT, lmh.bk, lmh.tb, x_tb] + acc
        dfs = [
            ("DF2_BLOCK_SZ", f"{self.block}u"),
            ("LMH_MT", str(gm)),
            ("LMH_AF", str(self.af)),
            ("LMH_TOPK", "16"),
            ("LMH_NC", str(nc)),
            ("LMH_VALID", str(v_loc)),
            ("LMH_TREE_G", str(tree_g)),
            ("LMH_TK_L1_OFF", str(tk_l1_off)),
            ("LMH_MB_OFF", str(mb_off)),
        ]
        kd = lambda src, cta, rt, cfg, cra=None: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=lmh.crs, compile_time_args=cta, runtime_args=rt,
            common_runtime_args=cra or [], config=cfg, defines=dfs,
        )
        kernels = [
            kd("df2_lmh_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
            kd("df2_lmh_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor(), cra=self._df2_lmh_cxy),
            kd("df2_lmh_compute.cpp", [lmh.KT, lmh.bk], rc,
               ttnn.ComputeConfigDescriptor(math_fidelity=self._df2_lmh_fid, fp32_dest_acc_en=True, math_approx_mode=False)),
        ]
        cb = lambda idx, n, fmt, pg: ttnn.CBDescriptor(  # noqa: E731
            total_size=pg * n, core_ranges=lmh.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=pg)],
        )
        cbs = [
            cb(0, gm * lmh.KT, x_fmt, x_tb),
            cb(1, 2 * lmh.KT, lmh.w.dtype, lmh.tb),
            cb(2, nb_max * lmh.KT, lmh.w.dtype, lmh.tb),
            cb(16, 8, ttnn.float32, 4096),
            cb(3, 1, ttnn.uint32, slot_bytes),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=lmh.crs, initial_value=0) for i in range(4)]
        ttnn.generic_op([x_use, lmh.w, out_topk], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        if gm == 8:
            del x_use

    def _run_dev_walk(self, hp_tile):
        """C3-2 opt-in B-core on-device 4-way merge + HiFi4 lattice walk -> 1KB L1 _walk_toks_d."""
        ls_src = self._anc_rm if self._coalesce_prep else self._ls_d
        ls_row = self.B if self._coalesce_prep else 0
        ls_page_b = (H * 2) if self._coalesce_prep else 256
        io = [hp_tile, ls_src, self._pred_cb_d, self._succ_cb_d, self.topk_ag_buf, self._walk_toks_d]
        acc = [v for t in (hp_tile, ls_src, self._pred_cb_d, self._succ_cb_d) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [
            self.topk_ag_buf.buffer_address(), self._walk_c0_phys.x, self._walk_c0_phys.y,
            hp_tile.buffer_address(), ls_src.buffer_address(),
            self._pred_cb_d.buffer_address(), self._succ_cb_d.buffer_address(),
            self._walk_toks_d.buffer_address(),
        ]
        ct_base = [self.B, self.nd, self.block - 1, self.lmh.V, int(self._lmh_compact_rows), ls_row, ls_page_b] + acc
        wdefs = [("DF2_WALK_V2", "1")] if self._fast_v3 else []
        kd = lambda src, cta, rt, cra_, cfg, dfs=None: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._walk_crs, compile_time_args=cta, runtime_args=rt, common_runtime_args=cra_,
            defines=dfs or [], config=cfg,
        )
        kernels = [
            kd("df2_walk_dm.cpp", [0] + ct_base, self._walk_rr, cra, ttnn.ReaderConfigDescriptor(), dfs=wdefs),
            kd("df2_walk_dm.cpp", [1] + ct_base, self._walk_rr, cra, ttnn.WriterConfigDescriptor(), dfs=wdefs),
            kd("df2_walk_compute.cpp", [self.block - 1], [], [], self._walk_cc),
        ]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=self._walk_sems, cbs=self._walk_cbs))

    def _run_pack_d2h(self, hp_tile):
        """1-core L1/DRAM raw-byte pack of topk_ag_buf + active hp rows into 1 Card-0 D2H tensor."""
        io = [self.topk_ag_buf, hp_tile, self._pack_d2h]
        acc = [v for t in (hp_tile, self._pack_d2h) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct = [self.nt_m, self.block, self._pack_tk_bytes, 8, int(self._pack_d2h_l1)] + acc
        cra = [self.topk_ag_buf.buffer_address(), hp_tile.buffer_address(), self._pack_d2h.buffer_address()]
        kd = ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/df2_pack_d2h_batch_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._pack_c0_crs,
            compile_time_args=ct,
            runtime_args=[],
            common_runtime_args=cra,
            config=ttnn.ReaderConfigDescriptor(),
        )
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=self._pack_cbs))

    def _run_body(self):
        if self._ls_c0_bcast:
            self.dft._ag4.bcast4_rm(self._ls_d, src_c0=self._ls_d_c0)
        if self._dev_emb and self._emb_dev is not None:
            self._run_prep(anc_override=self._emb_dev, dev_emb=True)
        else:
            self._run_prep()
        imc = L1 if (self.M <= 64 or self.dft._draft_l1 or (self._fuse and self.M <= 128)) else DRAM
        emb_copy = (imc == L1) and (self.emb_d.memory_config() != L1)
        emb_in = ttnn.to_memory_config(self.emb_d, imc) if emb_copy else self.emb_d
        cb_in = ttnn.to_memory_config(self.cos_b, imc) if emb_copy else self.cos_b
        sb_in = ttnn.to_memory_config(self.sin_b, imc) if emb_copy else self.sin_b
        ls_src = self._anc_rm if self._coalesce_prep else self._ls_d
        ls_row = self.B if self._coalesce_prep else 0
        ls_page_b = (H * 2) if self._coalesce_prep else 256
        hid = self.dft.block_fwd(
            emb_in, self.kv_buf, cb_in, sb_in, self.mask_d, self.B, block=self.block,
            ls_src=ls_src, ls_row=ls_row, ls_page_b=ls_page_b, maxc=self.maxc,
        )
        v_loc = min(self.vocab_real, self.lmh.V)
        if self._use_df2_lmh:
            if len(self._lmh_groups) == 1:
                self._run_df2_lmh(hid, self.topk_bufs[0], self._lmh_groups[0])
            else:
                r0 = 0
                for gi, gm in enumerate(self._lmh_groups):
                    r1 = r0 + 32 * gm
                    h_sub = ttnn.slice(hid, [0, 0, r0, 0], [1, 1, r1, H], memory_config=DRAM)
                    self._run_df2_lmh(h_sub, self.topk_bufs[gi], gm)
                    del h_sub
                    r0 = r1
        else:
            if len(self._lmh_groups) == 1:
                gm = self._lmh_groups[0]
                self.lmh(hid, amax=self.topk_bufs[0], valid=v_loc, rows=32 * gm, topk=16, row0=0, noout=True, af=self.af, mt=gm)
            else:
                r0 = 0
                for gi, gm in enumerate(self._lmh_groups):
                    r1 = r0 + 32 * gm
                    h_sub = ttnn.slice(hid, [0, 0, r0, 0], [1, 1, r1, H], memory_config=DRAM)
                    self.lmh(h_sub, amax=self.topk_bufs[gi], valid=v_loc, rows=32 * gm, topk=16, row0=0, noout=True, af=self.af, mt=gm)
                    del h_sub
                    r0 = r1
        if self._ag4 is not None:
            _v3_max_m = 256 if self._fast_v3 else 128
            tk_mc = L1 if ((self._fuse and self.M <= 128) or (self._fast_v2 and self.dft._draft_l1 and self.M <= _v3_max_m)) else DRAM
            tk_all = self.topk_bufs[0] if len(self.topk_bufs) == 1 else ttnn.concat(self.topk_bufs, dim=2, memory_config=tk_mc)
            self._ag4.ag_small_rm(tk_all, self.topk_ag_buf)
            if len(self.topk_bufs) > 1:
                del tk_all
        hp = self._proj_lin(hid, out_mc=imc)
        if self._dev_walk:
            self._run_dev_walk(hp)
        elif self._pack_d2h is not None:
            self._run_pack_d2h(hp)
        else:
            ttnn.copy(ttnn.to_layout(hp, ttnn.ROW_MAJOR_LAYOUT), self.hproj_out)
        del hid, hp
        if emb_copy:
            del emb_in, cb_in, sb_in

    def _run_append_body(self, tap_bufs):
        _mm_opt = (
            (os.environ.get("Q4_DF2_MM_OPT", "0") == "1")
            or (os.environ.get("Q4_DF2_BATCH_MM_OPT", "0") == "1")
            or self._fuse
            or self._fast_v2
        )
        _max_l1_m = 256 if self._fast_v3 else 128
        imc = L1 if (self.M <= 64 or (_mm_opt and self.dft.tp4 and self.dft._draft_l1 and self.M <= _max_l1_m)) else DRAM
        taps_m = ttnn.concat(tap_bufs, dim=3, memory_config=imc)
        cs_copy = (imc == L1) and (self.cos_b.memory_config() != L1)
        cb_in = ttnn.to_memory_config(self.cos_b, imc) if cs_copy else self.cos_b
        sb_in = ttnn.to_memory_config(self.sin_b, imc) if cs_copy else self.sin_b
        self.dft.append_ctx_kv_batch(taps_m, cb_in, sb_in, self.kv_buf, self.app_pos, B=self.B, block=self.block)
        del taps_m
        if cs_copy:
            del cb_in, sb_in

    def warmup_and_capture(self, tap_bufs=None, emb_table=None, mask_tok=MASK_TOKEN_ID, emb_dev=None):
        if emb_dev is not None or emb_table is not None:
            self._ensure_dev_emb(emb_table, emb_dev=emb_dev)
        if emb_table is not None and not self._msk_loaded:
            m_t = emb_table[int(mask_tok)].to(torch.bfloat16).view(1, 1, 1, H).contiguous()
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(m_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep), self._msk_rm)
            self._msk_loaded = True
        self._ls_h.zero_()
        self._pack_ls_into_anc()
        if self._coalesce_prep:
            mt = self._anc_mt if self._anc_mt is not None else ttnn.from_torch(self._anc_h, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep)
            ttnn.copy_host_to_device_tensor(mt, self._anc_rm)
        else:
            self._upload_ls(cq_id=0)
        self._run_body()
        ttnn.synchronize_device(self.dev)
        if self._tid is None:
            self._dev_emb_traced = bool(self._dev_emb and self._emb_dev is not None)
            self._tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_body()
            ttnn.end_trace_capture(self.dev, self._tid, cq_id=0)
            ttnn.synchronize_device(self.dev)
        if tap_bufs is not None and self._tid_app is None:
            self._app_pos_h.zero_()
            for b in range(self.B):
                self._app_pos_h[0, 0, 0, 2 * b] = 0
                self._app_pos_h[0, 0, 0, 2 * b + 1] = 1
            mt_ap = self._app_pos_mt if self._app_pos_mt is not None else ttnn.from_torch(
                self._app_pos_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep
            )
            ttnn.copy_host_to_device_tensor(mt_ap, self.app_pos)
            self._run_append_body(tap_bufs)
            ttnn.synchronize_device(self.dev)
            self._tid_app = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_append_body(tap_bufs)
            ttnn.end_trace_capture(self.dev, self._tid_app, cq_id=0)
            ttnn.synchronize_device(self.dev)

    def draft_batch(self, anchors, Ls, emb_table, trace=True, mask_tok=MASK_TOKEN_ID):
        """Draft 7 candidate tokens for each of B_real streams at positions Ls[b]."""
        if self._dev_emb and self._emb_dev is None:
            self._ensure_dev_emb(emb_table)
        if not self._msk_loaded:
            m_t = emb_table[int(mask_tok)].to(torch.bfloat16).view(1, 1, 1, H).contiguous()
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(m_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep), self._msk_rm)
            self._msk_loaded = True
        anc_p = self._pad_list(anchors)
        Ls_p = self._pad_list(Ls)
        for b in range(self.B):
            self._ls_h[0, 0, 0, b] = int(Ls_p[b])
            self._ls_h[0, 0, 0, 32 + b] = int(anc_p[b])
        use_dev_emb = (
            self._dev_emb
            and (self._emb_dev is not None)
            and ((not trace) or (self._tid is None) or self._dev_emb_traced)
        )
        if use_dev_emb:
            self._upload_ls(cq_id=1 if self._ls_cq1 else 0)
        else:
            if self._fast_io and self._anc_u16 is not None:
                if self._emb_u16_cache is None or self._emb_u16_cache[0] != id(emb_table):
                    et_bf = emb_table if emb_table.dtype == torch.bfloat16 else emb_table.to(torch.bfloat16)
                    self._emb_u16_cache = (id(emb_table), et_bf.view(torch.uint16).numpy())
                np.take(self._emb_u16_cache[1], anc_p, axis=0, out=self._anc_u16)
            else:
                self._anc_h[0, 0, :self.B].copy_(emb_table[[int(a) for a in anc_p]].to(torch.bfloat16))
            if self._coalesce_prep:
                self._pack_ls_into_anc()
                mt_anc = self._anc_mt if self._anc_mt is not None else ttnn.from_torch(self._anc_h, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep)
                ttnn.copy_host_to_device_tensor(mt_anc, self._anc_rm)
            else:
                mt_anc = self._anc_mt if self._anc_mt is not None else ttnn.from_torch(self._anc_h, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep)
                ttnn.copy_host_to_device_tensor(mt_anc, self._anc_rm)
                self._upload_ls(cq_id=1 if self._ls_cq1 else 0)
        if trace and self._tid is not None:
            _blk = not (self._fast_io and (self._dev_walk or self._topk_ag_c0 is not None))
            ttnn.execute_trace(self.dev, self._tid, cq_id=0, blocking=_blk)
        else:
            self._run_body()
            ttnn.synchronize_device(self.dev)
        if self._dev_walk:
            raw_t = ttnn.to_torch(self._walk_toks_c0).view(torch.int32).numpy().view(np.uint32).reshape(32, 8)
            return raw_t[:self.B_real, :self.block - 1].astype(np.int64).tolist()
        return self.extract_draft_tokens(anc_p)[:self.B_real]

    def append_ctx_batch(self, tap_bufs, L0s, keeps, trace=True, update_rope=False):
        """1-shot traced O(1) batched append of keeps[b] (0..8) rows per stream at L0s[b] for ALL B in {2,4,8,12,16,32}."""
        L0_p = self._pad_list(L0s)
        kp_p = list(keeps) + [0] * (self.B - len(keeps))
        if update_rope:
            for b in range(self.B):
                self._ls_h[0, 0, 0, b] = int(L0_p[b])
            if self._coalesce_prep:
                self._pack_ls_into_anc()
                mt_anc = self._anc_mt if self._anc_mt is not None else ttnn.from_torch(self._anc_h, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep)
                ttnn.copy_host_to_device_tensor(mt_anc, self._anc_rm)
            else:
                self._upload_ls(cq_id=0)
                if self._ls_c0_bcast:
                    self.dft._ag4.bcast4_rm(self._ls_d, src_c0=self._ls_d_c0)
            if self._dev_emb and self._emb_dev is not None:
                self._run_prep(anc_override=self._emb_dev, dev_emb=True)
            else:
                self._run_prep()
        self._app_pos_h.zero_()
        any_kp = False
        for b in range(self.B):
            L0, kp = int(L0_p[b]), int(kp_p[b])
            if kp > 0:
                assert L0 + kp <= self.maxc, (b, L0, kp, self.maxc)
                any_kp = True
            self._app_pos_h[0, 0, 0, 2 * b] = L0
            self._app_pos_h[0, 0, 0, 2 * b + 1] = kp
        if not any_kp:
            return
        mt_ap = self._app_pos_mt if self._app_pos_mt is not None else ttnn.from_torch(
            self._app_pos_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep
        )
        ttnn.copy_host_to_device_tensor(mt_ap, self.app_pos)
        if trace and self._tid_app is not None:
            ttnn.execute_trace(self.dev, self._tid_app, cq_id=0, blocking=(not self._async_commit))
        else:
            self._run_append_body(tap_bufs)
            ttnn.synchronize_device(self.dev)

    def fast_walk_batch(self, ids_n, vals_n, hp_n, anchors):
        """Vectorized O(B*S*K*R) exact bf16-rounded greedy selector walk across B streams (or C fast_walk_hproj)."""
        B = len(anchors)
        n_draft = self.block - 1
        if self._c_walk and self._c_walk_lib is not None:
            ids_c = np.ascontiguousarray(ids_n, dtype=np.int32)
            vals_c = np.ascontiguousarray(vals_n, dtype=np.float32)
            hp_c = np.ascontiguousarray(hp_n, dtype=np.float32)
            K = int(ids_c.shape[2])
            R = int(hp_c.shape[2])
            fn = self._c_walk_lib.fast_walk_hproj
            p_pred = self._pred_u16.ctypes.data
            p_succ = self._succ_u16.ctypes.data
            out_c = self._c_walk_out
            id_stride = n_draft * K * 4
            hp_stride = n_draft * R * 4
            out_stride = n_draft * 4
            id_base = ids_c.ctypes.data
            val_base = vals_c.ctypes.data
            hp_base = hp_c.ctypes.data
            out_base = out_c.ctypes.data
            for b in range(B):
                fn(n_draft, K, R, id_base + b * id_stride, val_base + b * id_stride,
                   hp_base + b * hp_stride, p_pred, p_succ, int(anchors[b]), out_base + b * out_stride)
            return out_c[:B].astype(np.int64).tolist()
        s_all = (self._succ_u16[ids_n].astype(np.uint32) << 16).view(np.float32)  # [B, n_draft, 16, 256]
        prev_ids = np.asarray(anchors, dtype=np.int64)
        out = np.empty((B, n_draft), dtype=np.int64)
        ar = np.arange(B)
        for e in range(n_draft):
            p_vec = (self._pred_u16[prev_ids].astype(np.uint32) << 16).view(np.float32) * hp_n[:, e, :]
            ed = (s_all[:, e] * p_vec[:, None, :]).sum(axis=2)
            u = ed.view(np.uint32)
            ed_bf = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)
            best = np.argmax(ed_bf + vals_n[:, e], axis=1)
            prev_ids = ids_n[ar, e, best]
            out[:, e] = prev_ids
        return out.tolist()

    def extract_draft_tokens(self, anchors):
        """Read coalesced Card-0 topk_ag_buf + hproj_out D2H (or 1x packed D2H) and run vectorized walk."""
        n_draft = self.block - 1
        if self._pack_d2h_c0 is not None:
            raw_u16 = ttnn.to_torch(self._pack_d2h_c0).view(torch.uint16).numpy().reshape(-1)
            tk_u32 = raw_u16[:self._pack_tk_u16].view(np.uint32)
            if self._lmh_compact_rows:
                raw = tk_u32.reshape(self.nd, self.B, n_draft, 32)
            else:
                raw = tk_u32.reshape(self.nd, self.B, self.block, 32)[:, :, 1:, :]
            va = raw[:, :, :, :16].view(np.float32).transpose(1, 2, 0, 3).reshape(self.B, n_draft, self.nd * 16)
            offs = (np.arange(self.nd, dtype=np.int64) * self.lmh.V)[:, None, None, None]
            ia = (raw[:, :, :, 16:].astype(np.int64) + offs).transpose(1, 2, 0, 3).reshape(self.B, n_draft, self.nd * 16)
            ord16 = np.argsort(-va, axis=2, kind="mergesort")[:, :, :16]
            bi = np.arange(self.B)[:, None, None]
            ei = np.arange(n_draft)[None, :, None]
            vals_n = va[bi, ei, ord16]
            ids_n = ia[bi, ei, ord16]
            hp_u16 = raw_u16[self._pack_tk_u16:].reshape(self.B, n_draft, 256)
            hp_n = (hp_u16.astype(np.uint32) << 16).view(np.float32)
            return self.fast_walk_batch(ids_n, vals_n, hp_n, anchors)
        if self._topk_ag_c0 is not None:
            if self._lmh_compact_rows:
                raw = ttnn.to_torch(self._topk_ag_c0).view(torch.int32).numpy().view(np.uint32).reshape(self.nd, self.B, n_draft, 32)
            else:
                raw = ttnn.to_torch(self._topk_ag_c0).view(torch.int32).numpy().view(np.uint32).reshape(self.nd, self.B, self.block, 32)[:, :, 1:, :]
            va = raw[:, :, :, :16].view(np.float32).transpose(1, 2, 0, 3).reshape(self.B, n_draft, self.nd * 16)
            offs = (np.arange(self.nd, dtype=np.int64) * self.lmh.V)[:, None, None, None]
            ia = (raw[:, :, :, 16:].astype(np.int64) + offs).transpose(1, 2, 0, 3).reshape(self.B, n_draft, self.nd * 16)
            ord16 = np.argsort(-va, axis=2, kind="mergesort")[:, :, :16]
            bi = np.arange(self.B)[:, None, None]
            ei = np.arange(n_draft)[None, :, None]
            vals_n = va[bi, ei, ord16]
            ids_n = ia[bi, ei, ord16]
        else:
            vals_list, ids_list = [], []
            for gi, gm in enumerate(self._lmh_groups):
                b_g = gm * (32 // self.block)
                dts = ttnn.get_device_tensors(self.topk_bufs[gi])
                r_stride = n_draft if self._lmh_compact_rows else self.block
                if len(dts) == 1:
                    raw = ttnn.to_torch(dts[0]).reshape(b_g, r_stride, 32)
                    if not self._lmh_compact_rows:
                        raw = raw[:, 1:, :]
                    vals_list.append(raw[:, :, :16].view(torch.float32).numpy())
                    ids_list.append(raw[:, :, 16:].to(torch.int64).numpy())
                else:
                    v_parts, id_parts = [], []
                    for d_i, dt_t in enumerate(dts):
                        rd = ttnn.to_torch(dt_t).view(torch.int32).numpy().view(np.uint32).reshape(b_g, r_stride, 32)
                        if not self._lmh_compact_rows:
                            rd = rd[:, 1:, :]
                        v_parts.append(rd[:, :, :16].view(np.float32))
                        id_parts.append(rd[:, :, 16:].astype(np.int64) + d_i * self.lmh.V)
                    va = np.concatenate(v_parts, axis=2)
                    ia = np.concatenate(id_parts, axis=2)
                    ord16 = np.argsort(-va, axis=2, kind="mergesort")[:, :, :16]
                    bi = np.arange(b_g)[:, None, None]
                    ei = np.arange(n_draft)[None, :, None]
                    vals_list.append(va[bi, ei, ord16])
                    ids_list.append(ia[bi, ei, ord16])
            vals_n = np.concatenate(vals_list, axis=0)
            ids_n = np.concatenate(ids_list, axis=0)
        hp_n = ttnn.to_torch(self._hproj_c0).float().reshape(self.B, self.block, -1)[:, 1:, :].numpy()
        return self.fast_walk_batch(ids_n, vals_n, hp_n, anchors)

    def close(self):
        for tid in (self._tid, self._tid_app):
            if tid is not None:
                try:
                    ttnn.release_trace(self.dev, tid)
                except Exception:
                    pass
        self._tid = self._tid_app = None
        to_free = [self.hproj_out, self.emb_d, self.cos_b, self.sin_b, self.mask_d,
                   self._anc_rm, self._msk_rm, self._ls_d, self._ls_d_c0, self._ctab_d, self._stab_d,
                   self.app_pos, self._taps_full, self._cos_c, self._sin_c, self.topk_ag_buf,
                   self._pred_cb_d, self._succ_cb_d, self._walk_toks_d, self._pack_d2h]
        to_free.extend(self.topk_bufs)
        for k, v in self.kv_buf:
            to_free.extend([k, v])
        if self._owns_dft:
            self.dft.close()
        for t in to_free:
            if t is not None:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
