# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# bsfp4/wrapper/shfuse_bf8.py: 1-Program Generalized Fused BF8 TPShared.
# Replaces TPShared.__call__'s 8 unfused TTNN ops with ONE Dual-NOC native bfloat8_b program (ZERO requantization!).
# Supports:
#   - H=2048 (64 spread10 cores, Qwen4) AND H=2560 (80 spread10 cores, Qwen3.8)
#   - Arbitrary IT = I_loc // 32 (e.g., IT=4/8/16 for Qwen4, IT=5/10/11/20 for Qwen3.8)
#   - M=1..128 (MT=1 for B=1 M=8 & B=4 M=32; MT=2/3/4 for B=32 M=64/96/128) across ND=1, 2, 4!
# Opt-in via Q4_SH_FUSE_BF8=1 (default OFF).

import os
import torch
import ttnn

_KDIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels"))
H, I_FULL = 2048, 512
_RUNNERS = {}


def sh_fuse_bf8_enabled() -> bool:
    return os.environ.get("Q4_SH_FUSE_BF8", "0") == "1"


def _sh_fuse_mt8_enabled() -> bool:
    return (
        (os.environ.get("Q4_SH_FUSE_MT8", "0") == "1")
        or (os.environ.get("PFL_SH_FUSE_BF8", "0") == "1")
        or (os.environ.get("PFL_SH_FUSE_MCAST", "0") == "1")
    )


def pack_shfuse_p1(gp_shard: torch.Tensor, up_shard: torch.Tensor, sg: torch.Tensor) -> torch.Tensor:
    """Pack [I_loc, H] gate + [I_loc, H] up + [1, H] sg -> [1, 1, (2*IT+1)*32, HT*32] tile-col-major."""
    i_loc, h_dim = int(gp_shard.shape[0]), int(gp_shard.shape[1])
    assert i_loc % 32 == 0 and h_dim % 32 == 0, f"Expected 32-aligned shapes, got {gp_shard.shape}"
    it = i_loc // 32
    ht = h_dim // 32
    sg_bcast = sg.reshape(1, h_dim).T.repeat(1, 32)  # [H, 32]: every col == sg -> zero col-bcast in kernel!
    w_full = torch.cat([gp_shard.T, up_shard.T, sg_bcast], dim=1)  # [H, (2*it+1)*32]
    return (
        w_full.reshape(ht, 32, 2 * it + 1, 32)
        .permute(2, 1, 0, 3)
        .contiguous()
        .reshape(1, 1, (2 * it + 1) * 32, ht * 32)
    )


def pack_shfuse_p2(dn_shard: torch.Tensor) -> torch.Tensor:
    """Pack [H, I_loc] down_proj -> [1, 1, HT*32, IT*32] tile-col-major."""
    h_dim, i_loc = int(dn_shard.shape[0]), int(dn_shard.shape[1])
    assert i_loc % 32 == 0 and h_dim % 32 == 0, f"Expected 32-aligned shapes, got {dn_shard.shape}"
    it = i_loc // 32
    ht = h_dim // 32
    return (
        dn_shard.T.reshape(it, 32, ht, 32)
        .permute(2, 1, 0, 3)
        .contiguous()
        .reshape(1, 1, ht * 32, it * 32)
    )


def _acc(*ts):
    out = []
    for t in ts:
        out.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    return out


def _cores_to_crs(coords):
    """Merge arbitrary logical (x, y) coords into compact column-merged ttnn.CoreRangeSet."""
    by_x = {}
    for x, y in coords:
        by_x.setdefault(x, []).append(y)
    vruns = []
    for x in sorted(by_x):
        ys = sorted(set(by_x[x]))
        y0 = y1 = ys[0]
        for y in ys[1:]:
            if y == y1 + 1:
                y1 = y
            else:
                vruns.append((x, x, y0, y1))
                y0 = y1 = y
        vruns.append((x, x, y0, y1))
    # Merge horizontally adjacent identical y-spans
    merged = []
    for x0, x1, y0, y1 in vruns:
        if merged and merged[-1][1] + 1 == x0 and merged[-1][2] == y0 and merged[-1][3] == y1:
            px0, _, py0, py1 = merged[-1]
            merged[-1] = (px0, x1, py0, py1)
        else:
            merged.append((x0, x1, y0, y1))
    return ttnn.CoreRangeSet({
        ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))
        for (x0, x1, y0, y1) in merged
    })


def _choose_ks_plan(ht: int, it: int, max_cores: int = 110):
    """Pick balanced (ks, ks_sg) dividing ht such that max(ht, 2*it*ks) + ks_sg <= max_cores."""
    divs = [d for d in (8, 5, 4, 2, 1) if ht % d == 0]
    ks = None
    for d in divs:
        if 2 * it * d <= max_cores - 2:
            ks = d
            break
    assert ks is not None, f"Cannot schedule Phase 1 on {max_cores} cores for ht={ht}, it={it}"
    rem = max_cores - max(ht, 2 * it * ks)
    sg_cap = max(ks, 4)
    ks_sg = None
    for d in divs:
        if d <= rem and d <= sg_cap:
            ks_sg = d
            break
    assert ks_sg is not None, f"Cannot schedule sg cores (rem={rem}) for ht={ht}, it={it}, ks={ks}"
    return ks, ks_sg


class _SharedFusedPlan:
    """Compiled geometry, RTAs, CBs, and semaphores for a specific (H, IT, MT, fid, fp32_acc, mcast_x)."""

    def __init__(self, dev, h_dim: int, it: int, mt: int, fid: str, fp32_acc: bool, mcast_x: bool = False):
        self.dev = dev
        self.H = int(h_dim)
        self.ht = self.H // 32
        self.it = int(it)
        self.mt = int(mt)
        self.fid = str(fid)
        self.fp32_acc = bool(fp32_acc)
        assert self.ht in (64, 80), f"SharedFusedBF8 supports H=2048 (ht=64) or H=2560 (ht=80), got H={self.H}"
        max_mt = 8 if _sh_fuse_mt8_enabled() else 4
        assert 1 <= self.mt <= max_mt, f"SharedFusedBF8 supports MT=1..{max_mt} (M=1..{max_mt*32}), got MT={self.mt}"
        assert self.it >= 1, f"Invalid it={self.it}"

        g = dev.compute_with_storage_grid_size()
        assert g.x >= 11 and g.y >= 10, f"Expected >=11x10 Blackhole grid, got {g.x}x{g.y}"
        max_cores = g.x * g.y

        self.ks, self.ks_sg = _choose_ks_plan(self.ht, self.it, max_cores=max_cores)
        self.k_per = self.ht // self.ks
        self.k_per_sg = self.ht // self.ks_sg
        self.n_kred_cb = max(2 * self.ks - 1, self.ks_sg - 1, 1)
        self.mcast_x = bool(
            mcast_x
            and (self.ks == self.ks_sg)
            and (2 * self.it + 1 <= g.x)
            and (self.ks <= g.y)
        )

        def phys(x, y):
            c = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            return c.x, c.y

        if self.ht == 64:
            # 64 spread10 cores (3 physically contiguous NOC_0 rectangles)
            rect_defs = [
                ((0, 0), (2, 9), 2, 9, 29),   # West (excludes self (0,0))
                ((7, 0), (9, 9), 2, 9, 30),   # East A
                ((10, 0), (10, 3), 0, 3, 4),  # East B
            ]
            sp_cores = []
            for y in range(10):
                cols = [0, 1, 2, 7, 8, 9, 10] if y < 4 else [0, 1, 2, 7, 8, 9]
                for x in cols:
                    sp_cores.append((x, y))
            extra_pool = (
                [(3, y) for y in range(10)]
                + [(x, y) for x in (4, 5, 6) for y in range(10)]
                + [(10, y) for y in range(4, 10)]
            )
        else:
            # 80 spread10 cores (2 physically contiguous NOC_0 rectangles: West 4x10 + East 4x10)
            rect_defs = [
                ((0, 0), (3, 9), 3, 9, 39),   # West (excludes self (0,0))
                ((7, 0), (10, 9), 3, 9, 40),  # East
            ]
            sp_cores = []
            for y in range(10):
                for x in (0, 1, 2, 3, 7, 8, 9, 10):
                    sp_cores.append((x, y))
            extra_pool = [(x, y) for x in (4, 5, 6) for y in range(10)]

        assert len(sp_cores) == self.ht and sp_cores[0] == (0, 0)

        # Verify physical contiguity of NOC_0 multicast rectangles
        phys_rects = []
        for (lx0, ly0), (lx1, ly1), dx, dy, nd in rect_defs:
            px0, py0 = phys(lx0, ly0)
            px1, py1 = phys(lx1, ly1)
            assert px1 - px0 == dx and py1 - py0 == dy, (
                f"Non-contiguous physical rect ({lx0},{ly0})..({lx1},{ly1}) -> ({px0},{py0})..({px1},{py1})"
            )
            phys_rects.append((px0, py0, px1, py1, nd))
        self.n_mcast_rects = len(phys_rects)
        c0_x, c0_y = phys(0, 0)
        assert (c0_x, c0_y) == (phys_rects[0][0], phys_rects[0][1])

        # Assign Phase-1 gate/up cores (2*IT*KS) and sg cores (KS_SG)
        p2_set = set(sp_cores)
        xrects_per_kh = {}
        if self.mcast_x:
            # 11x8 (or (2*IT+1)xKS) logical rect: x=col (0..2*IT), y=kh (0..KS-1) -> 1D horizontal X multicast!
            p1_coords = [(x, y) for y in range(self.ks) for x in range(2 * self.it + 1)]
            active_cores = list(sp_cores) + [xy for xy in p1_coords if xy not in p2_set]
            self.n_cores = len(active_cores)
            for ex, ey in active_cores:
                if (ex, ey) in p2_set:
                    continue
                pex, pey = phys(ex, ey)
                for px0, py0, px1, py1, _ in phys_rects:
                    assert not (px0 <= pex <= px1 and py0 <= pey <= py1), (
                        f"Extra core ({ex},{ey}) phys=({pex},{pey}) collides with mcast rect ({px0},{py0})..({px1},{py1})"
                    )
            for kh in range(self.ks):
                pts = [phys(cx, kh) for cx in range(1, 2 * self.it + 1)]
                row_y = pts[0][1]
                assert all(p[1] == row_y for p in pts), f"Non-row-aligned physical coords on y={kh}: {pts}"
                runs = []
                for px in sorted(p[0] for p in pts):
                    if runs and px == runs[-1][1] + 1:
                        runs[-1][1] = px
                    else:
                        runs.append([px, px])
                rects = [(xa, row_y, xb, xb - xa + 1) for xa, xb in runs]
                assert 1 <= len(rects) <= 3 and sum(r[3] for r in rects) == 2 * self.it, (kh, rects)
                xrects_per_kh[kh] = rects
        else:
            n_gu = 2 * self.it * self.ks
            n_extra_gu = max(0, n_gu - self.ht)
            assert n_extra_gu + self.ks_sg <= len(extra_pool)
            gu_cores = sp_cores[:min(self.ht, n_gu)] + extra_pool[:n_extra_gu]
            sg_cores = extra_pool[n_extra_gu : n_extra_gu + self.ks_sg]
            active_cores = sp_cores + extra_pool[:n_extra_gu + self.ks_sg]
            self.n_cores = len(active_cores)

            # Verify no extra core lies inside any physical multicast rectangle
            for ex, ey in extra_pool[:n_extra_gu + self.ks_sg]:
                pex, pey = phys(ex, ey)
                for px0, py0, px1, py1, _ in phys_rects:
                    assert not (px0 <= pex <= px1 and py0 <= pey <= py1), (
                        f"Extra core ({ex},{ey}) phys=({pex},{pey}) collides with mcast rect ({px0},{py0})..({px1},{py1})"
                    )

        self.crs = _cores_to_crs(active_cores)

        # Common geometry RTAs: [c0_x, c0_y] + 3 rect slots of 5 uint32s (17 uint32s total)
        geom = [c0_x, c0_y]
        for r in range(3):
            if r < len(phys_rects):
                geom.extend(phys_rects[r])
            else:
                geom.extend([0, 0, 0, 0, 0])
        self._geom_crta = geom

        # Per-core metadata dictionaries
        p2_map = {xy: p2_cid for p2_cid, xy in enumerate(sp_cores)}
        p1_map = {}
        if self.mcast_x:
            for col in range(2 * self.it):
                i_pair = col if col < self.it else (col - self.it)
                rx, ry = phys(i_pair, 0)
                for kh in range(self.ks):
                    xy = (col, kh)
                    is_red = 1 if (col < self.it and kh == 0) else 0
                    if col < self.it:
                        kred_slot = (kh - 1) if kh > 0 else 0
                    else:
                        kred_slot = (self.ks - 1) + kh
                    p1_map[xy] = (0, col, kh * self.k_per, self.k_per, is_red, rx, ry, kred_slot, kh)
            s0_x, s0_y = phys(2 * self.it, 0)
            for kh in range(self.ks_sg):
                xy = (2 * self.it, kh)
                is_red = 1 if kh == 0 else 0
                kred_slot = (kh - 1) if kh > 0 else 0
                p1_map[xy] = (1, 2 * self.it, kh * self.k_per_sg, self.k_per_sg, is_red, s0_x, s0_y, kred_slot, kh)
        else:
            for g_idx, xy in enumerate(gu_cores):
                col = g_idx // self.ks
                kh = g_idx % self.ks
                k_start = kh * self.k_per
                is_red = 1 if (col < self.it and kh == 0) else 0
                i_pair = col if col < self.it else (col - self.it)
                red_g_idx = i_pair * self.ks
                rx, ry = phys(*gu_cores[red_g_idx])
                if col < self.it:
                    kred_slot = (kh - 1) if kh > 0 else 0
                else:
                    kred_slot = (self.ks - 1) + kh
                p1_map[xy] = (0, col, k_start, self.k_per, is_red, rx, ry, kred_slot, kh)

            s0_x, s0_y = phys(*sg_cores[0])
            for s, xy in enumerate(sg_cores):
                is_red = 1 if s == 0 else 0
                kred_slot = (s - 1) if s > 0 else 0
                p1_map[xy] = (1, 2 * self.it, s * self.k_per_sg, self.k_per_sg, is_red, s0_x, s0_y, kred_slot, s)

        rt_dm = ttnn.RuntimeArgs()
        rt_cp = ttnn.RuntimeArgs()
        for x, y in active_cores:
            has_p2 = 1 if (x, y) in p2_map else 0
            p2_cid = p2_map.get((x, y), 0)
            ht_idx = p2_cid
            if (x, y) in p1_map:
                is_sg, col, k_start, k_cnt, is_red, rx, ry, kred_slot, kh_i = p1_map[(x, y)]
                has_p1 = 1
            else:
                has_p1 = is_sg = col = k_start = k_cnt = is_red = rx = ry = kred_slot = kh_i = 0
            dm_args = [has_p1, is_sg, has_p2, p2_cid, col, k_start, k_cnt, is_red, rx, ry, kred_slot, ht_idx]
            if self.mcast_x:
                if has_p1:
                    xlx, xly = phys(0, kh_i)
                    xrects = xrects_per_kh[kh_i] if col == 0 else []
                else:
                    xlx = xly = 0
                    xrects = []
                flat_xr = []
                for ri in range(3):
                    flat_xr.extend(xrects[ri] if ri < len(xrects) else (0, 0, 0, 0))
                dm_args.extend([xlx, xly, len(xrects)] + flat_xr)
            rt_dm[x][y] = dm_args
            rt_cp[x][y] = [has_p1, is_sg, has_p2, k_cnt, is_red]

        self._rt_dm = rt_dm
        self._rt_cp = rt_cp
        self._dm_src = os.path.join(_KDIR, "shfuse_bf8_dm.cpp")
        self._cp_src = os.path.join(_KDIR, "shfuse_bf8_compute.cpp")
        self._dm_defs = [("SHFUSE_BF8_MCAST_X", "1")] if self.mcast_x else []
        n_sems = 7 if self.mcast_x else 5
        self._sems = [
            ttnn.SemaphoreDescriptor(id=sid, core_ranges=self.crs, initial_value=0)
            for sid in range(n_sems)
        ]

        def cb(idx, n, dt, ps):
            return ttnn.CBDescriptor(
                total_size=n * ps,
                core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)],
            )

        out_cb_n = 8 if self.mt > 4 else (4 if self.mt >= 2 else 1)
        self._cbs = [
            cb(0,  8 * self.mt,                 ttnn.bfloat16, 2048),  # cb_x (double-buffered 4*MT bursts)
            cb(1,  8,                           ttnn.bfloat8_b, 1088), # cb_w1 (double-buffered 4-tile bursts)
            cb(2,  self.mt,                     ttnn.bfloat16, 2048),  # cb_p1
            cb(3,  self.n_kred_cb * self.mt,    ttnn.bfloat16, 2048),  # cb_kred
            cb(4,  self.mt,                     ttnn.bfloat16, 2048),  # cb_a_out
            cb(5,  (self.it + 1) * self.mt,     ttnn.bfloat16, 2048),  # cb_act_all
            cb(6,  self.it,                     ttnn.bfloat8_b, 1088), # cb_w2
            cb(16, out_cb_n,                    ttnn.bfloat16, 2048),  # cb_out
            cb(17, 1,                           ttnn.uint32,   64),    # cb_val
        ]

        fl = self.fid.lower()
        if fl == "lofi":
            self._mf, self._defs = ttnn.MathFidelity.LoFi, [("SHFUSE_BF8_LOFI", "1")]
        elif fl == "hifi2":
            self._mf, self._defs = ttnn.MathFidelity.HiFi2, [("SHFUSE_BF8_HIFI2", "1")]
        else:
            self._mf, self._defs = ttnn.MathFidelity.HiFi4, []

    def run(self, x, w_p1, w_p2, out):
        io = [x, w_p1, w_p2, out]
        acc_ctas = _acc(*io)
        base_cta = [self.ht, self.it, self.ks, self.ks_sg, self.n_kred_cb, self.mt, self.n_mcast_rects]
        crta = [x.buffer_address(), w_p1.buffer_address(), w_p2.buffer_address(), out.buffer_address()] + self._geom_crta

        k0 = ttnn.KernelDescriptor(
            kernel_source=self._dm_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[0] + base_cta + acc_ctas,
            runtime_args=self._rt_dm,
            common_runtime_args=crta,
            defines=self._dm_defs,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=self._dm_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[1] + base_cta + acc_ctas,
            runtime_args=self._rt_dm,
            common_runtime_args=crta,
            defines=self._dm_defs,
            config=ttnn.WriterConfigDescriptor(),
        )
        kc = ttnn.KernelDescriptor(
            kernel_source=self._cp_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[self.it, self.ks, self.ks_sg, self.n_kred_cb, self.mt],
            runtime_args=self._rt_cp,
            defines=self._defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=self._mf,
                fp32_dest_acc_en=self.fp32_acc,
                dst_full_sync_en=(self.mt > 4),
                math_approx_mode=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=self._sems, cbs=self._cbs)
        ttnn.generic_op(io, prog)
        return out


class SharedFusedBF8:
    """1-Program Generalized Fused BF8 TPShared (SwiGLU + sigmoid gate) for H=2048/2560, arbitrary IT, M=1..128."""

    def __init__(self, dev, nd: int = 1, fid: str = None, fp32_acc: bool = True,
                 H: int = None, i_full: int = None, it: int = None, mcast_x: bool = False):
        self.dev = dev
        self.nd = int(nd)
        assert self.nd in (1, 2, 4), f"Unsupported nd={nd}"
        self.fid = str(fid if fid is not None else os.environ.get("Q4_SH_FUSE_FID", "HiFi4"))
        self.fp32_acc = bool(fp32_acc)
        self.mcast_x = bool(mcast_x)
        self._plans = {}

        # Optional eager plan build when (H, it) is explicitly provided (or legacy Qwen4 default)
        if H is not None or it is not None or i_full is not None:
            h_eff = int(H if H is not None else 2048)
            it_eff = int(it) if it is not None else ((int(i_full if i_full is not None else I_FULL) // self.nd) // 32)
            p = self._get_plan(h_eff, it_eff, 1)
            self.H = p.H
            self.it = p.it
            self.ks = p.ks
            self.k_per = p.k_per
            self.ks_sg = p.ks_sg
            self.n_kred_cb = p.n_kred_cb
            self.crs = p.crs
        else:
            self.H = 2048
            self.it = (I_FULL // self.nd) // 32
            self.ks = 2 * self.nd
            self.k_per = 64 // self.ks
            self.ks_sg = 4
            self.n_kred_cb = 2 * self.ks - 1

    def _get_plan(self, h_dim: int, it: int, mt: int) -> _SharedFusedPlan:
        key = (int(h_dim), int(it), int(mt), self.mcast_x)
        p = self._plans.get(key)
        if p is None:
            p = _SharedFusedPlan(
                self.dev, h_dim=h_dim, it=it, mt=mt, fid=self.fid, fp32_acc=self.fp32_acc, mcast_x=self.mcast_x
            )
            self._plans[key] = p
        return p

    def __call__(self, x, w_p1, w_p2, out=None, memory_config=None):
        m_rows = int(x.shape[-2])
        h_dim = int(x.shape[-1])
        it_val = int(w_p2.shape[-1]) // 32
        allow_mt8 = _sh_fuse_mt8_enabled()
        max_m = 512 if allow_mt8 else 128
        assert 1 <= m_rows <= max_m, f"SharedFusedBF8 supports M=1..{max_m}, got {m_rows}"
        assert h_dim in (2048, 2560), f"SharedFusedBF8 supports H in (2048, 2560), got {h_dim}"
        if allow_mt8 and m_rows > 256:
            assert m_rows % 32 == 0, f"SharedFusedBF8 M>256 requires 32-aligned M, got {m_rows}"
            mc = ttnn.DRAM_MEMORY_CONFIG if memory_config is None else memory_config
            parts = []
            for r0 in range(0, m_rows, 256):
                r1 = min(m_rows, r0 + 256)
                xs = ttnn.slice(x, [0, 0, r0, 0], [1, 1, r1, h_dim], memory_config=mc)
                parts.append(self(xs, w_p1, w_p2, memory_config=mc))
                ttnn.deallocate(xs)
            res = ttnn.concat(parts, dim=2, memory_config=mc)
            for p in parts:
                ttnn.deallocate(p)
            if out is not None:
                ttnn.copy(res, out)
                ttnn.deallocate(res)
                return out
            return res
        mt = (m_rows + 31) // 32
        plan = self._get_plan(h_dim, it_val, mt)
        if out is None:
            mc = ttnn.L1_MEMORY_CONFIG if memory_config is None else memory_config
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, m_rows, h_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc
            )
        return plan.run(x, w_p1, w_p2, out)


def get_shfuse_runner(dev, nd: int, fid: str = None, fp32_acc: bool = True,
                      H: int = None, i_full: int = None, it: int = None, mcast_x: bool = False) -> SharedFusedBF8:
    fid_s = str(fid if fid is not None else os.environ.get("Q4_SH_FUSE_FID", "HiFi4"))
    key = (id(dev), int(nd), fid_s, bool(fp32_acc), H, i_full, it, bool(mcast_x))
    r = _RUNNERS.get(key)
    if r is None:
        r = SharedFusedBF8(dev, nd=nd, fid=fid_s, fp32_acc=fp32_acc, H=H, i_full=i_full, it=it, mcast_x=bool(mcast_x))
        _RUNNERS[key] = r
    return r
