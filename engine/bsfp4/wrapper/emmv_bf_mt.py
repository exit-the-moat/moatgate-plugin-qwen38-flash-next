# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# bsfp4/wrapper/emmv_bf_mt.py: Multi-Tile Single-Copy Native BF4/BF8 ExpertMMV + RouteMT (MT=2,3,4,8; M=64..256).
# Opt-in via Q4_DF2_MT_EMMV=1 (default OFF). Zero side effects on import.

import os
import torch
import ttnn

try:
    import flash_cfg as _FC
except Exception:
    _FC = None

_KDIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels"))


def _acc(*ts):
    out = []
    for t in ts:
        out.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    return out


class RouteMT:
    """Multi-core on-card MT router (M=64..256, K=10, E=512 -> packed u16 RM ids & bf16 RM wts)."""

    def __init__(self, device, M: int = 128, K: int = 10, E_routed: int = 512):
        assert M % 32 == 0 and 32 <= M <= 256, f"RouteMT expects M in 32..256 multiple of 32, got {M}"
        assert 1 <= K <= 16 and E_routed % 32 == 0
        self.device = device
        self.M = int(M)
        self.K = int(K)
        self.E_routed = int(E_routed)
        self.ns = self.M * self.K
        self.id_pad = ((self.ns + 31) // 32) * 32
        self.id_bytes = self.id_pad * 2
        assert self.id_bytes <= 5120, f"id_bytes={self.id_bytes} > 5120"

        self.fast = (os.environ.get("Q4_ROUTE_MT_FAST", "0") == "1")
        g = device.compute_with_storage_grid_size()
        self.dual_risc = self.fast and (self.M >= 64)
        self.nc = min(self.M, g.x * g.y) if not self.dual_risc else min((self.M + 1) // 2, g.x * g.y)
        self._cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(self.nc)]
        self._crs = ttnn.num_cores_to_corerangeset(self.nc, g, True)
        self._c0 = device.worker_core_from_logical_core(self._cores[0])
        self._src = os.path.join(_KDIR, "route_mt_dm.cpp")

        base, rem = divmod(self.M, self.nc)
        self._rta = ttnn.RuntimeArgs()
        cur = 0
        for i, c in enumerate(self._cores):
            cnt = base + (1 if i < rem else 0)
            self._rta[c.x][c.y] = [i, cur, cnt]
            cur += cnt
        assert cur == self.M

        nt_lg = self.E_routed // 32
        cb = lambda idx, pg: ttnn.CBDescriptor(
            total_size=pg,
            core_ranges=self._crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.uint32, page_size=pg)],
        )
        self._cbs = [
            cb(0, (2 if self.dual_risc else 1) * nt_lg * 128),
            cb(1, self.M * 64),
            cb(2, 2 * self.id_bytes),
        ]
        self._sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self._crs, initial_value=0)]

    def alloc_outputs(self, memory_config=None):
        mc = ttnn.DRAM_MEMORY_CONFIG if memory_config is None else memory_config
        ids = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, self.id_pad]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.device, mc
        )
        wts = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, self.id_pad]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.device, mc
        )
        return ids, wts

    def __call__(self, lg_dev, ids_dev, wts_dev):
        ct = [self.M, self.K, self.E_routed, self.nc, self.id_pad] + _acc(lg_dev, ids_dev, wts_dev)
        crta = [lg_dev.buffer_address(), ids_dev.buffer_address(), wts_dev.buffer_address(), self._c0.x, self._c0.y]
        if self.dual_risc:
            ks = [
                ttnn.KernelDescriptor(
                    kernel_source=self._src,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self._crs,
                    compile_time_args=ct,
                    runtime_args=self._rta,
                    common_runtime_args=crta,
                    defines=[("ROUTE_MT_FAST", "1"), ("ROUTE_MT_DUAL_RISC", "1"), ("ROUTE_MT_ROLE", "0")],
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=self._src,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self._crs,
                    compile_time_args=ct,
                    runtime_args=self._rta,
                    common_runtime_args=crta,
                    defines=[("ROUTE_MT_FAST", "1"), ("ROUTE_MT_DUAL_RISC", "1"), ("ROUTE_MT_ROLE", "1")],
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ]
        else:
            defs = [("ROUTE_MT_FAST", "1")] if self.fast else []
            ks = [
                ttnn.KernelDescriptor(
                    kernel_source=self._src,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self._crs,
                    compile_time_args=ct,
                    runtime_args=self._rta,
                    common_runtime_args=crta,
                    defines=defs,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ]
        pd = ttnn.ProgramDescriptor(
            kernels=ks,
            semaphores=self._sems,
            cbs=self._cbs,
        )
        return ttnn.generic_op([lg_dev, ids_dev, wts_dev], pd)


class ExpertMMV_BF4BF8_MT:
    """Multi-Tile Single-Copy Native BF4/BF8 MoE (MT in {2, 3, 4, 8}; M = 64, 96, 128, 256).

    Loads every unique active expert weight (w_gu & w_dn) ONCE across all MT tiles, skipping empty
    (u, mt) tiles in P1 compute, P1_MIDW writes, P2_MID NOC_1 multicasts, and P2 compute!
    """

    def __init__(
        self,
        dev,
        mt: int = 4,
        ep_n: int = 1,
        tp_moe: int = 4,
        k: int = None,
        fid: str = None,
        fp32_acc: bool = True,
        mid_bf8: bool = True,
        bu_u: int = None,
        fast: bool = None,
        dual_noc: bool = None,
    ):
        assert mt in (2, 3, 4, 8), f"ExpertMMV_BF4BF8_MT supports mt in (2,3,4,8), got {mt}"
        self.dev = dev
        self.mt = int(mt)
        self.m_rows = self.mt * 32
        self.tp_moe = int(tp_moe)
        assert self.tp_moe in (1, 4)
        self.ep_n = 1 if self.tp_moe > 1 else int(ep_n)
        self.H = int(getattr(_FC, "H", 2560))
        self.I = int(getattr(_FC, "I", 512))
        self.E_routed = int(getattr(_FC, "E", 512))
        self.k = int(getattr(_FC, "K", 10) if k is None else k)
        self.kt_gu = self.H // 32
        self.ht_dn = self.H // 32
        self.it_full = self.I // 32
        self.it_dn = self.it_full // self.tp_moe if self.tp_moe > 1 else self.it_full
        if fid is not None:
            self.fid = str(fid)
        elif os.environ.get("Q4_EMMV_MT_LOFI", "0") == "1":
            self.fid = "LoFi"
        else:
            self.fid = os.environ.get("Q4_EMMV_FID", "LoFi")
        self.fp32_acc = bool(fp32_acc)
        self.mid_bf8 = bool(mid_bf8)
        _dn_env = os.environ.get("Q4_EMMV_MT_DUAL_NOC", "0").lower()
        self.dual_noc = (self.mt >= 3 if _dn_env == "auto" else (_dn_env == "1")) if dual_noc is None else bool(dual_noc)
        self.fast = True if self.dual_noc else ((os.environ.get("Q4_EMMV_MT_FAST", "0") == "1") if fast is None else bool(fast))

        if bu_u is None:
            env_bu = os.environ.get("Q4_DF2_MT_EMMV_BU_U", "")
            if env_bu:
                self.bu_u = int(env_bu)
            elif self.fast and self.mt == 2 and self.tp_moe == 4:
                self.bu_u = 16
            else:
                self.bu_u = 2 if self.mt >= 8 else 8
        else:
            self.bu_u = int(bu_u)
        assert self.bu_u in (1, 2, 4, 8, 12, 16)
        def_sblk = 24 if (self.fast and self.mt == 2 and self.tp_moe == 4) else (8 if self.mt >= 8 else 16)
        self.max_slots_blk = int(os.environ.get("Q4_DF2_MT_EMMV_SLOTS_BLK", str(def_sblk)))
        assert self.max_slots_blk >= self.mt, f"max_slots_blk={self.max_slots_blk} < mt={self.mt}"

        g = dev.compute_with_storage_grid_size()
        assert g.x >= 11 and g.y >= 10, f"Expected >=11x10 grid on Blackhole, got {g.x}x{g.y}"
        self.gx, self.gy = 11, 10
        self.nc = self.gx * self.gy
        self.crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))})

        def phys(x, y):
            c = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            return c.x, c.y

        # Spread10 layout (80 cores for H=2560, 64 cores for H=2048)
        p1_0 = phys(6, 9)
        self._mbox = [p1_0[0], p1_0[1]]
        row_cols = {}
        p2_map = {}
        ht_cur = 0
        for y in range(10):
            if self.ht_dn == 80:
                cols = [0, 1, 2, 3, 7, 8, 9, 10]
            else:
                cols = [0, 1, 2, 7, 8, 9, 10] if y < 4 else [0, 1, 2, 7, 8, 9]
            row_cols[y] = cols
            lx, ly = phys(cols[0], y)
            self._mbox.extend([lx, ly])
            for x in cols:
                p2_map[(x, y)] = ht_cur
                ht_cur += 1
        assert ht_cur == self.ht_dn

        non_p2 = [(6, 9)] + [
            (cx, cy) for cx in (3, 4, 5, 6, 10) for cy in range(self.gy)
            if (cx, cy) not in p2_map and (cx, cy) != (6, 9)
        ]
        p2_list = [(cx, cy) for cx in (0, 7, 1, 8, 2, 9, 3, 10) for cy in range(self.gy) if (cx, cy) in p2_map]
        if self.fast:
            # Place A_MCAST leaders (0,0) and (0,1) at me = nc-2, nc-1 so kernel assigns reduced P1 weight cleanly!
            a_ldrs = [xy for xy in ((0, 0), (0, 1)) if xy in p2_map]
            p2_list = [xy for xy in p2_list if xy not in a_ldrs] + a_ldrs
        assert len(non_p2) == self.nc - self.ht_dn and len(p2_list) == self.ht_dn
        me_map = {kxy: idx for idx, kxy in enumerate(non_p2 + p2_list)}

        # 3-rect physical multicast descriptors for A_MCAST
        full_set = {phys(x, y) for x in range(self.gx) for y in range(self.gy)}
        x_runs = []
        for px in sorted({p[0] for p in full_set}):
            if x_runs and px == x_runs[-1][1] + 1:
                x_runs[-1][1] = px
            else:
                x_runs.append([px, px])
        a_rects = []
        for xa, xb in x_runs:
            ys = [py for (px, py) in full_set if xa <= px <= xb]
            a_rects.append((xa, min(ys), xb, max(ys), (xb - xa + 1) * (max(ys) - min(ys) + 1)))
        assert 1 <= len(a_rects) <= 3 and sum(r[4] for r in a_rects) == self.nc, a_rects
        l0p, l1p = phys(0, 0), phys(0, 1)
        self._v2_a_crta = [l0p[0], l0p[1], l1p[0], l1p[1], len(a_rects)]
        for ri in range(3):
            self._v2_a_crta.extend(a_rects[ri] if ri < len(a_rects) else (0, 0, 0, 0, 0))

        self._rta = ttnn.RuntimeArgs()
        for y in range(self.gy):
            ax0, ay0 = phys(0, y)
            ax1, ay1 = phys(self.gx - 1, y)
            cols = row_cols[y]
            m_lx, m_ly = phys(cols[0], y)
            fol_pts = [phys(cx, y) for cx in cols[1:]]
            assert all(p[1] == m_ly for p in fol_pts)
            m_fol = len(fol_pts)
            fx_runs = []
            for px in sorted(p[0] for p in fol_pts):
                if fx_runs and px == fx_runs[-1][1] + 1:
                    fx_runs[-1][1] = px
                else:
                    fx_runs.append([px, px])
            assert 1 <= len(fx_runs) <= 2, (y, fx_runs)
            r0 = fx_runs[0]
            r1 = fx_runs[1] if len(fx_runs) > 1 else [0, 0]
            fol_pad = [r0[0], r0[1], r0[1] - r0[0] + 1, r1[0], r1[1], (r1[1] - r1[0] + 1) if len(fx_runs) > 1 else 0]
            for x in range(self.gx):
                is_p2 = 1 if (x, y) in p2_map else 0
                ht = p2_map.get((x, y), 0)
                is_a_ldr = 1 if (x == 0 and y == 0) else (2 if (x == 0 and y == 1) else 0)
                is_m_ldr = 1 if (is_p2 and x == cols[0]) else 0
                self._rta[x][y] = [
                    me_map[(x, y)], is_p2, ht,
                    is_a_ldr, ax0, ay0, ax1, ay1,
                    is_m_ldr, m_lx, m_ly, m_fol,
                ] + fol_pad

        # Compact mid_w: L1 for MT<=4 (<=52 KB/core); DRAM for MT>=8 (frees 101 KB/core L1 for DF2BatchVerifyMT!)
        dt_mid = ttnn.bfloat8_b if self.mid_bf8 else ttnn.bfloat16
        max_mid_slots = min(self.E_routed * self.mt, self.m_rows * self.k)
        l1_mid_def = "0" if self.mt >= 8 else os.environ.get("Q4_TP_MOE_L1_MID", "1")
        use_l1_mid = (self.tp_moe == 4) and (os.environ.get("Q4_DF2_MT_EMMV_L1_MID", l1_mid_def) == "1")
        mid_mc = ttnn.L1_MEMORY_CONFIG if use_l1_mid else ttnn.DRAM_MEMORY_CONFIG
        self.mid_w = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, max_mid_slots * 32, self.it_dn * 32]),
            dt_mid, ttnn.TILE_LAYOUT, dev, mid_mc,
        )

        # Dummy cxy (used only when ep_n > 1)
        v = torch.zeros((1, 128), dtype=torch.int32)
        self.cxy = ttnn.from_torch(
            v, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
        )

        n_sems = 16 if self.dual_noc else 8
        self._sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(n_sems)]
        self._dm_src = os.path.join(_KDIR, "emmv_bf_mt_dm.cpp")
        self._cp_src = os.path.join(_KDIR, "emmv_bf_mt_compute.cpp")
        self._cb_cache = {}

    def _get_cbs(self, a_bf8: int, dn_bf4: int, has_sh: int = 0):
        key = (a_bf8, dn_bf4, has_sh)
        cbs = self._cb_cache.get(key)
        if cbs is not None:
            return cbs
        dt_a = ttnn.bfloat8_b if a_bf8 else ttnn.bfloat16
        tb_a = 1088 if a_bf8 else 2048
        dt_w2 = ttnn.bfloat4_b if dn_bf4 else ttnn.bfloat8_b
        tb_w2 = 576 if dn_bf4 else 1088
        dt_mid = ttnn.bfloat8_b if self.mid_bf8 else ttnn.bfloat16
        tb_mid = 1088 if self.mid_bf8 else 2048

        def cb(idx, n, dt, ps):
            return ttnn.CBDescriptor(
                total_size=n * ps,
                core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)],
            )

        cbs = [
            cb(0,  self.mt * self.kt_gu,                  dt_a,          tb_a),
            cb(1,  2 * 2 * self.kt_gu,                    ttnn.bfloat4_b, 576),
            cb(2,  2 * self.bu_u * self.it_dn,            dt_w2,         tb_w2),
            cb(3,  2 * self.mt,                           ttnn.bfloat16, 2048),
            cb(4,  max(2, self.mt),                       ttnn.bfloat16, 2048),
            cb(5,  8 if self.fast else 4,                 dt_mid,        tb_mid),
            cb(6,  2 * self.max_slots_blk * self.it_dn,   dt_mid,        tb_mid),
            cb(7,  self.mt if has_sh else 1,              ttnn.bfloat16, 2048),
            cb(8,  1,                                     ttnn.uint32,   640),
            cb(9,  1,                                     ttnn.uint8,    32768),
            cb(16, self.mt,                               ttnn.bfloat16, 2048),
        ]
        self._cb_cache[key] = cbs
        return cbs

    def __call__(self, A, w_gu, w_dn, ids, wt, sh=None, out=None):
        assert int(A.shape[-2]) == self.m_rows, f"Expected A rows={self.m_rows}, got {A.shape}"
        if out is None:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, self.m_rows, self.H]),
                ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG,
            )
        has_sh = 1 if sh is not None else 0
        sh_t = sh if sh is not None else out

        a_bf8 = 1 if A.dtype == ttnn.bfloat8_b else 0
        dn_pgb = int(w_dn.shape[-1])
        if dn_pgb == 4352:
            dn_bf4, wtb_dn, pt_dn = 0, 1088, 4
        elif dn_pgb == 4608:
            dn_bf4, wtb_dn, pt_dn = 1, 576, 8
        elif dn_pgb == 2304:
            dn_bf4, wtb_dn, pt_dn = 1, 576, 4
        elif dn_pgb == 2880:
            dn_bf4, wtb_dn, pt_dn = 1, 576, 5
        elif dn_pgb == 5440:
            dn_bf4, wtb_dn, pt_dn = 0, 1088, 5
        else:
            raise ValueError(f"Unsupported w_dn page bytes {dn_pgb}")

        ids_bytes = int(ids.shape[-1]) * 2
        assert ids_bytes <= 5120, f"ids_bytes={ids_bytes} > 5120"

        io = [A, w_gu, w_dn, ids, wt, self.cxy, self.mid_w, sh_t, out]
        acc_ctas = _acc(*io)
        crta = [
            A.buffer_address(), w_gu.buffer_address(), w_dn.buffer_address(),
            ids.buffer_address(), wt.buffer_address(), self.cxy.buffer_address(),
            self.mid_w.buffer_address(), sh_t.buffer_address(), out.buffer_address(),
            ids_bytes,
        ] + self._mbox + self._v2_a_crta

        base_cta = [self.m_rows, self.k, self.ep_n, wtb_dn, pt_dn, has_sh, a_bf8, self.nc, int(self.mid_bf8)]
        dm_defs = [
            ("EMMV_MT", str(self.mt)),
            ("EMMV_KT_GU", str(self.kt_gu)),
            ("EMMV_HT_DN", str(self.ht_dn)),
            ("EMMV_E_ROUTED", str(self.E_routed)),
            ("EMMV_NP_GU", str(self.it_dn)),
            ("EMMV_IT_DN", str(self.it_dn)),
            ("EMMV_BU_U_MAX", str(self.bu_u)),
            ("EMMV_MAX_SLOTS_BLK", str(self.max_slots_blk)),
        ]
        if self.fast:
            dm_defs.append(("EMMV_MT_FAST", "1"))
        if self.dual_noc:
            dm_defs.append(("EMMV_MT_DUAL_NOC", "1"))
        if os.environ.get("EMMV_ZONES") == "1":
            dm_defs.append(("EMMV_ZONES", "1"))

        k0 = ttnn.KernelDescriptor(
            kernel_source=self._dm_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[0] + base_cta + acc_ctas,
            runtime_args=self._rta,
            common_runtime_args=crta,
            defines=dm_defs,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=self._dm_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[1] + base_cta + acc_ctas,
            runtime_args=self._rta,
            common_runtime_args=crta,
            defines=dm_defs,
            config=ttnn.WriterConfigDescriptor(),
        )

        mf = ttnn.MathFidelity.LoFi if self.fid.lower() == "lofi" else ttnn.MathFidelity.HiFi2
        cp_defs = [
            ("EMMV_MT", str(self.mt)),
            ("EMMV_KT_GU", str(self.kt_gu)),
            ("EMMV_NP_GU", str(self.it_dn)),
            ("EMMV_IT_DN", str(self.it_dn)),
            ("EMMV_BU_U_MAX", str(self.bu_u)),
            ("EMMV_MAX_SLOTS_BLK", str(self.max_slots_blk)),
        ]
        if self.fast:
            cp_defs.append(("EMMV_MT_FAST", "1"))
        if self.fid.lower() == "lofi":
            cp_defs.append(("EMMV_BF_LOFI", "1"))

        # MT<=4 fits in 4 fp32 DEST registers (DST_SYNC_HALF); MT=8 uses 8 fp32 DEST registers (DST_SYNC_FULL)!
        dst_full = (self.mt > 4)
        kc = ttnn.KernelDescriptor(
            kernel_source=self._cp_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[has_sh],
            defines=cp_defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=mf,
                fp32_dest_acc_en=self.fp32_acc,
                dst_full_sync_en=dst_full,
                math_approx_mode=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[k0, k1, kc],
            semaphores=self._sems,
            cbs=self._get_cbs(a_bf8, dn_bf4, has_sh),
        )
        ttnn.generic_op(io, prog)
        return out

    def close(self):
        for t in (self.mid_w, self.cxy):
            if t is not None:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
        self.mid_w = self.cxy = None
