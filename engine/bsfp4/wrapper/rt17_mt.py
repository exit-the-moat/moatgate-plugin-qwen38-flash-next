# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# bsfp4/wrapper/rt17_mt.py: Single-Program 80-Core Fused Multi-Tile Router17MT
# for M in {32, 64, 128} (MT in {1, 2, 4}), H=2560, E=512, K=10.
# Opt-in via Q4_RT17_MT=1 (default OFF). Zero requantization (keeps native bf8 router weights!).

import os
import torch
import ttnn

_KDIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels"))


def _acc(*ts):
    out = []
    for t in ts:
        out.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    return out


def pack_w_rt17_mt(w_hxe: torch.Tensor, H: int = 2560, E: int = 512) -> torch.Tensor:
    """Pack [H, E] (KT=H//32, NT=E//32) into N-major tile stream [1, 1, 32, NT*KT*32] for Router17MT."""
    kt = H // 32
    nt = E // 32
    assert tuple(w_hxe.shape) == (H, E), (w_hxe.shape, H, E)
    t = w_hxe.reshape(kt, 32, nt, 32).permute(2, 0, 1, 3).contiguous()
    return t.reshape(nt * kt, 32, 32).permute(1, 0, 2).reshape(1, 1, 32, nt * kt * 32).contiguous()


def pack_router_weight_device(router_w, dev, rep_mapper=None, H: int = 2560, E: int = 512):
    """Pack an existing on-device router weight [1, 1, H, E] preserving its exact native dtype (ZERO requant!)."""
    dts = ttnn.get_device_tensors(router_w)
    rw = ttnn.to_torch(dts[0]).float().reshape(H, E)
    w_pk = pack_w_rt17_mt(rw, H=H, E=E)
    mm = rep_mapper if rep_mapper is not None else ttnn.ReplicateTensorToMesh(dev)
    return ttnn.from_torch(
        w_pk,
        dtype=router_w.dtype,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mm,
    )


class Router17MT:
    """80-core (16 N-tiles x 5 K-splits) single-program fused router for M in {32, 64, 128} (H=2560, E=512, K=10).

    Outputs match:
      - out_bf16_rm=True  (default, RouteMT format for df2_verify_mt.py):
          ids: [1, 1, 1, pad32(M*K)] uint16 ROW_MAJOR (tail 0xFFFF)
          wts: [1, 1, 1, pad32(M*K)] uint16 ROW_MAJOR (bf16 RNE bits, tail 0)
      - out_bf16_rm=False (Route8Verify format for df2_batched_b4.py at M=32):
          ids: [1, 1, 1, pad32(M*K)] uint16 ROW_MAJOR
          wts: [1, 1, M*K, 1]        float32 TILE
    """

    def __init__(
        self,
        device,
        M: int = 64,
        K: int = 10,
        H: int = 2560,
        E: int = 512,
        fid: str = None,
        out_bf16_rm: bool = True,
        mcast_a: bool = None,
    ):
        assert M in (32, 64, 128), f"Router17MT supports M in (32, 64, 128), got {M}"
        assert H == 2560 and E == 512 and 1 <= K <= 16, (H, E, K)
        self.device = device
        self.M = int(M)
        self.MT = self.M // 32
        self.K = int(K)
        self.H = int(H)
        self.E = int(E)
        self.kt = self.H // 32       # 80
        self.nt = self.E // 32       # 16
        self.ks = 5
        self.half = self.kt // (2 * self.ks)  # 8
        assert self.half * 2 * self.ks == self.kt and (self.half & (self.half - 1)) == 0
        self.nc_m = min(self.M, self.nt * self.ks)  # 32, 64, or 80
        self.max_r_cnt = (self.M + self.nc_m - 1) // self.nc_m

        self.ns = self.M * self.K
        self.id_pad = ((self.ns + 31) // 32) * 32
        self.id_bytes = self.id_pad * 2
        assert self.id_bytes % 64 == 0, f"id_bytes={self.id_bytes} must be multiple of 64"
        self.nwt = (self.ns + 31) // 32
        self.out_bf16_rm = bool(out_bf16_rm)

        if fid is None:
            fid_str = os.environ.get("Q4_RT17_MT_FID", "HiFi2")
        else:
            fid_str = str(fid)
        self.fid_lofi = (fid_str.lower() == "lofi")
        self.fid_enum = ttnn.MathFidelity.LoFi if self.fid_lofi else ttnn.MathFidelity.HiFi2
        self.fid_name = "LoFi" if self.fid_lofi else "HiFi2"

        if mcast_a is None:
            self.mcast_a = (os.environ.get("Q4_RT17_MT_MCAST", "1") == "1")
        else:
            self.mcast_a = bool(mcast_a)

        g = device.compute_with_storage_grid_size()
        assert g.x >= 11 and g.y >= 10, f"Router17MT expects >=11x10 grid, got {g.x}x{g.y}"

        # 80 cores on 11x10 grid: nt=0..10 at (nt, 0..4), nt=11..15 at (nt-11, 5..9)
        self.crs = ttnn.CoreRangeSet([
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, self.ks - 1)),
            ttnn.CoreRange(ttnn.CoreCoord(0, self.ks), ttnn.CoreCoord(self.nt - 12, 2 * self.ks - 1)),
        ])

        def phys(cx, cy):
            wc = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
            return wc.x, wc.y

        self._col_x = [phys(cx, 0)[0] for cx in range(11)]
        self._row_y = [phys(0, cy)[1] for cy in range(10)]
        self._reds = [
            phys(nt, 0) if nt < 11 else phys(nt - 11, self.ks)
            for nt in range(self.nt)
        ]

        # Precompute horizontal 1D multicast follower rects for each ks leader (nt=0, ks) -> nt=1..15
        mrects_per_ks = {}
        for k_i in range(self.ks):
            rects = []
            # Top row followers: logical (1..10, k_i)
            top_pts = [phys(cx, k_i) for cx in range(1, 11)]
            top_y = top_pts[0][1]
            assert all(p[1] == top_y for p in top_pts)
            x_runs = []
            for px in sorted(p[0] for p in top_pts):
                if x_runs and px == x_runs[-1][1] + 1:
                    x_runs[-1][1] = px
                else:
                    x_runs.append([px, px])
            for xa, xb in x_runs:
                rects.append((xa, top_y, xb, xb - xa + 1))

            # Bottom row followers: logical (0..4, k_i + 5)
            bot_pts = [phys(cx, self.ks + k_i) for cx in range(self.nt - 11)]
            bot_y = bot_pts[0][1]
            assert all(p[1] == bot_y for p in bot_pts)
            bx_runs = []
            for px in sorted(p[0] for p in bot_pts):
                if bx_runs and px == bx_runs[-1][1] + 1:
                    bx_runs[-1][1] = px
                else:
                    bx_runs.append([px, px])
            for xa, xb in bx_runs:
                rects.append((xa, bot_y, xb, xb - xa + 1))

            assert 1 <= len(rects) <= 4 and sum(r[3] for r in rects) == self.nt - 1, (k_i, rects)
            mrects_per_ks[k_i] = rects

        # Precompute per-core merge row assignment (cid = ks * 16 + nt)
        base_r, rem_r = divmod(self.M, self.nc_m)
        cid_rows = {}
        cur_r = 0
        for cid in range(self.nc_m):
            cnt = base_r + (1 if cid < rem_r else 0)
            cid_rows[cid] = (cur_r, cnt)
            cur_r += cnt
        assert cur_r == self.M

        self._rt_dm = ttnn.RuntimeArgs()
        self._rt_cp = ttnn.RuntimeArgs()
        for nt_i in range(self.nt):
            cx = nt_i if nt_i < 11 else (nt_i - 11)
            y0 = 0 if nt_i < 11 else self.ks
            rx, ry = self._reds[nt_i]
            for k_i in range(self.ks):
                cy = y0 + k_i
                px, py = phys(cx, cy)
                assert px == self._col_x[cx] and py == self._row_y[cy], (nt_i, k_i, px, py)
                cid = k_i * self.nt + nt_i
                r0, r_cnt = cid_rows.get(cid, (0, 0))
                ldr_x, ldr_y = phys(0, k_i)
                rects = mrects_per_ks[k_i] if nt_i == 0 else []
                flat_rects = []
                for ri in range(4):
                    flat_rects.extend(rects[ri] if ri < len(rects) else (0, 0, 0, 0))
                self._rt_dm[cx][cy] = [nt_i, k_i, rx, ry, r0, r_cnt, ldr_x, ldr_y, len(rects)] + flat_rects
                self._rt_cp[cx][cy] = [nt_i, k_i]

        self._sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(7)]
        self._dm_src = os.path.join(_KDIR, "rt17_mt_dm.cpp")
        self._cp_src = os.path.join(_KDIR, "rt17_mt_compute.cpp")
        self._cb_cache = {}

    def alloc_outputs(self, memory_config=None):
        mc = ttnn.L1_MEMORY_CONFIG if memory_config is None else memory_config
        ids = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, self.id_pad]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.device, mc
        )
        if self.out_bf16_rm:
            wts = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 1, self.id_pad]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.device, mc
            )
        else:
            wts = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, self.ns, 1]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, mc
            )
        return ids, wts

    def _get_cbs(self, a_dt, w_dt):
        key = (a_dt, w_dt)
        cbs = self._cb_cache.get(key)
        if cbs is not None:
            return cbs
        a_pg = 1088 if a_dt == ttnn.bfloat8_b else 2048
        w_pg = 1088 if w_dt == ttnn.bfloat8_b else 2048
        out_pg = (2 * self.id_bytes) if self.out_bf16_rm else (self.id_bytes + self.nwt * 4096)

        def cb(idx, n, dt, pg):
            return ttnn.CBDescriptor(
                total_size=n * pg,
                core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=pg)],
            )

        cbs = [
            cb(0,  self.MT * self.half,       a_dt,         a_pg),
            cb(1,  self.MT * self.half,       a_dt,         a_pg),
            cb(2,  self.half,                 w_dt,         w_pg),
            cb(3,  self.half,                 w_dt,         w_pg),
            cb(4,  self.MT,                   ttnn.float32, 4096),
            cb(5,  (self.ks - 1) * self.MT,   ttnn.float32, 4096),
            cb(6,  self.MT,                   ttnn.float32, 4096),
            cb(7,  1,                         ttnn.uint32,  self.max_r_cnt * self.E * 4),
            cb(8,  1,                         ttnn.uint32,  self.M * 64),
            cb(9,  1,                         ttnn.uint32,  out_pg),
            cb(10, 1,                         ttnn.uint32,  64),
        ]
        self._cb_cache[key] = cbs
        return cbs

    def __call__(self, xm, w_pk, ids_out=None, wts_out=None):
        assert int(xm.shape[-2]) == self.M and int(xm.shape[-1]) == self.H, (xm.shape, self.M, self.H)
        if ids_out is None or wts_out is None:
            ids_out, wts_out = self.alloc_outputs()
        a_pg = 1088 if xm.dtype == ttnn.bfloat8_b else 2048
        w_pg = 1088 if w_pk.dtype == ttnn.bfloat8_b else 2048

        ct_base = [
            self.M, self.MT, self.K, self.kt, self.nt, self.ks, self.half,
            self.nc_m, w_pg, a_pg, self.id_pad, int(self.out_bf16_rm), int(self.mcast_a),
        ] + _acc(xm, w_pk, ids_out, wts_out)

        crta = [
            xm.buffer_address(), w_pk.buffer_address(), ids_out.buffer_address(), wts_out.buffer_address(),
        ] + self._col_x + self._row_y

        cp_defs = [("RT17_MT_LOFI", "1")] if self.fid_lofi else []
        k0 = ttnn.KernelDescriptor(
            kernel_source=self._dm_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[0] + ct_base,
            runtime_args=self._rt_dm,
            common_runtime_args=crta,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=self._dm_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[1] + ct_base,
            runtime_args=self._rt_dm,
            common_runtime_args=crta,
            config=ttnn.WriterConfigDescriptor(),
        )
        kc = ttnn.KernelDescriptor(
            kernel_source=self._cp_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[self.MT, self.ks, self.half],
            runtime_args=self._rt_cp,
            defines=cp_defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=self.fid_enum,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
                math_approx_mode=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[k0, k1, kc],
            semaphores=self._sems,
            cbs=self._get_cbs(xm.dtype, w_pk.dtype),
        )
        ttnn.generic_op([xm, w_pk, ids_out, wts_out], prog)
        return ids_out, wts_out
