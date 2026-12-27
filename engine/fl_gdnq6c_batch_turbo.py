# SPDX-License-Identifier: Apache-2.0
"""Q4_GDN6C_TURBO=1 (default OFF): High-batch (B=1..64, R=8) 110-core CS=1 multi-item GDN verify
with 1-shot Rank-K Fused Lazy-Commit, ping-pong conv_hist / compact delta_cache (ZERO commit_batch DRAM copy!),
and opt-in Q4_GDN_VSPLIT=2|4|auto (default 1 / OFF) V-column splitting for B=1/B=4 speedups!

Key properties:
  - Processes ALL B independent R=8 verify streams (M = B*8, up to B=64 / M=512) in ONE SINGLE 110-core generic_op!
  - Uses CS=1 (NC=4) by default, or Q4_GDN_VSPLIT=2|4 (NC=2|1) splitting each V-head's 4 V-tile columns across 2x/4x cores
    (48 cores at B=1, 96 cores at B=4 on Qwen3.8 ND=4) with a 1-tile sibling sum-of-squares sync for exact RMSNorm!
  - Eliminates 8x 1-MB/stream/L state snapshots (7.68 GB @ B=32 -> 0.50 GB ping-pong delta_cache = 15x less DRAM)
    AND eliminates the entire commit_batch kernel (12.14 ms @ B=32 -> 0.00 ms!):
      * Commit of heterogeneous keeps[0..B-1] (0..8) is a 320-B meta_dev update + ping-pong toggle!
      * Next step's Phase C0 executes S_0 = D_tot * S_prev + K_scaled @ U_mat in ONE 4x4 tile matmul (~2.5 us/item),
        writing committed S_0 -> base_rec ONCE on NOC1 (100% overlapped with Phase C1 tk=0..7)!
      * Supports continuous batching seamlessly: newly inserted stream b simply sets prev_keep[b] = 0!
      * Supports ND=1 (Nv=32), ND=2 (Nv=16), and ND=4 (Nv=8/12) seamlessly!
"""
import os
import torch
import ttnn
import fl_gdnq5c

_HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(_HERE, "kernels")
BF16_TILE = 2048
FP32_TILE = 4096
ENABLED = os.environ.get("Q4_GDN6C_TURBO", "0") == "1"


def resolve_vsplit(B: int, Nv: int, max_cores: int = 110, vsplit=None) -> int:
    """Resolve Q4_GDN_VSPLIT (default '1' / OFF; supports 1, 2, 4, or 'auto')."""
    raw = os.environ.get("Q4_GDN_VSPLIT", "1") if vsplit is None else str(vsplit)
    raw = raw.strip().lower()
    if raw == "auto":
        if B * Nv * 4 <= max_cores:
            return 4
        if B * Nv * 2 <= max_cores:
            return 2
        return 1
    vs = int(raw)
    assert vs in (1, 2, 4), f"Q4_GDN_VSPLIT must be 1, 2, 4, or auto, got {raw!r}"
    return vs


def cs2_conv_pk_to_cs1_hist(conv_pk_cs2_list, conv_hist0, Nv, R=8):
    """Initialize CS=1 conv_hist0 [B*Nv, 11*512] bf16 RM (slots 0..2) from list of B CS=2 conv_pk [Nv*2, 3*512] tensors (ND=1/2/4)."""
    B = len(conv_pk_cs2_list)
    nd = len(ttnn.get_device_tensors(conv_pk_cs2_list[0]))
    outs = []
    for d in range(nd):
        out = torch.zeros(B * Nv, (3 + R) * 512, dtype=torch.bfloat16)
        for b, cp in enumerate(conv_pk_cs2_list):
            c = ttnn.to_torch(ttnn.get_device_tensors(cp)[d]).to(torch.bfloat16).reshape(Nv, 2, 3, 2, 16, 16)
            merged = c[:, 0].clone()
            merged[:, :, :, 10:12, :] = c[:, 1, :, :, 10:12, :]
            out[b * Nv:(b + 1) * Nv, :3 * 512] = merged.reshape(Nv, 3 * 512)
        outs.append(out)
    if nd == 1:
        src = ttnn.from_torch(outs[0], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(conv_hist0.device()))
    else:
        src = ttnn.from_torch(torch.cat(outs, dim=0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_mapper=ttnn.ShardTensorToMesh(conv_hist0.device(), dim=0))
    ttnn.copy_host_to_device_tensor(src, conv_hist0)


def fused_list_to_cs1_hist(fused_h_per_dev_list, conv_hist0, Nk, Nv, R=8):
    """Pack per-slot host fused conv states [B][nd] of [3, D] bf16 -> CS=1 conv_hist0 [B*Nv, 11*512] (ND=1/2/4)."""
    B = len(fused_h_per_dev_list)
    nd = len(fused_h_per_dev_list[0])
    RF = Nv // Nk
    KT0, VT0 = 4 * Nk, 8 * Nk
    outs = []
    for d in range(nd):
        out = torch.zeros(B * Nv, (3 + R) * 512, dtype=torch.bfloat16)
        for b in range(B):
            f_h = fused_h_per_dev_list[b][d].to(torch.bfloat16).reshape(3, -1, 32)
            for hv in range(Nv):
                hk = hv // RF
                for m in range(3):
                    tile16 = torch.zeros(16, 32, dtype=torch.bfloat16)
                    tile16[0:4] = f_h[m, 4 * hk:4 * hk + 4]
                    tile16[4:8] = f_h[m, KT0 + 4 * hk:KT0 + 4 * hk + 4]
                    tile16[8:12] = f_h[m, VT0 + 4 * hv:VT0 + 4 * hv + 4]
                    out[b * Nv + hv, m * 512:(m + 1) * 512] = fl_gdnq5c._pack_faces01(tile16)
        outs.append(out)
    if nd == 1:
        src = ttnn.from_torch(outs[0], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(conv_hist0.device()))
    else:
        src = ttnn.from_torch(torch.cat(outs, dim=0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_mapper=ttnn.ShardTensorToMesh(conv_hist0.device(), dim=0))
    ttnn.copy_host_to_device_tensor(src, conv_hist0)


def host_recs_to_base_rec(rec_h_per_dev_list, base_rec, Nv):
    """Pack per-slot host rec states [B][nd] of [1, Nv, 128, 128] bf16 -> base_rec [B, Nv, 128, 128] (ND=1/2/4)."""
    B = len(rec_h_per_dev_list)
    nd = len(rec_h_per_dev_list[0])
    outs = [torch.cat([rec_h_per_dev_list[b][d].to(torch.bfloat16).reshape(1, Nv, 128, 128) for b in range(B)], dim=0)
            for d in range(nd)]
    if nd == 1:
        src = ttnn.from_torch(outs[0], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(base_rec.device()))
    else:
        src = ttnn.from_torch(torch.cat(outs, dim=0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                              mesh_mapper=ttnn.ShardTensorToMesh(base_rec.device(), dim=0))
    ttnn.copy_host_to_device_tensor(src, base_rec)


class GDNBatchTurboState:
    """Compact persistent per-layer state for B streams (1x base_rec + ping-pong conv_hist + ping-pong delta_cache)."""

    def __init__(self, dev, B, Nv, R=8):
        assert 1 <= B <= 64 and R in (1, 2, 4, 8)
        self.dev, self.B, self.Nv, self.R = dev, B, Nv, R
        RM, TILE, DRAM = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
        self.base_rec = ttnn.allocate_tensor_on_device(ttnn.Shape([B, Nv, 128, 128]), ttnn.bfloat16, TILE, dev, DRAM)
        self.conv_hist0 = ttnn.allocate_tensor_on_device(ttnn.Shape([B * Nv, (3 + R) * 512]), ttnn.bfloat16, RM, dev, DRAM)
        self.conv_hist1 = ttnn.allocate_tensor_on_device(ttnn.Shape([B * Nv, (3 + R) * 512]), ttnn.bfloat16, RM, dev, DRAM)
        # Compact delta_cache: 8256 B/item = 2064 fp32 = 4128 bf16 (64-B aligned!)
        self.delta_cache0 = ttnn.allocate_tensor_on_device(ttnn.Shape([B * Nv, 4128]), ttnn.bfloat16, RM, dev, DRAM)
        self.delta_cache1 = ttnn.allocate_tensor_on_device(ttnn.Shape([B * Nv, 4128]), ttnn.bfloat16, RM, dev, DRAM)

    def load_base_recs(self, rec_list):
        """Pack list of B [1, Nv, 128, 128] tensors -> unified self.base_rec [B, Nv, 128, 128] (ND=1/2/4)."""
        nd = len(ttnn.get_device_tensors(rec_list[0]))
        per_b = [[ttnn.to_torch(ttnn.get_device_tensors(r)[d]).to(torch.bfloat16).reshape(1, self.Nv, 128, 128)
                  for d in range(nd)] for r in rec_list]
        host_recs_to_base_rec(per_b, self.base_rec, self.Nv)


class GDNBatchMeta:
    """Tiny 320-B host/device metadata tensor shared across ALL GDN layers (ZERO-copy trace-safe commit!)."""

    def __init__(self, dev, B):
        assert 1 <= B <= 64
        self.dev, self.B = dev, B
        self.pp = 0
        self.buf_h = torch.zeros(1, 80, dtype=torch.int32)
        self.buf_d = ttnn.from_torch(
            self.buf_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
        )

    def reset(self):
        self.pp = 0
        self.buf_h.zero_()
        self._upload()

    def set_keeps_and_flip(self, keeps, flip=True):
        """Commit heterogeneous keeps[0..B-1] (0..8) in <2 us total for ALL GDN layers (0 bytes DRAM copied!)."""
        assert len(keeps) == self.B
        if flip:
            self.pp ^= 1
        for b, k in enumerate(keeps):
            assert 0 <= int(k) <= 8, k
            self.buf_h[0, b] = int(k)
        self.buf_h[0, 64] = self.pp
        self._upload()

    def _upload(self):
        src = ttnn.from_torch(
            self.buf_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.dev),
        )
        ttnn.copy_host_to_device_tensor(src, self.buf_d)


class GDNChain6BatchTurbo(fl_gdnq5c.GDNChain5):
    """1-program 110-core CS=1 multi-item GDN verify with 1-shot Rank-K Fused Lazy-Commit + opt-in Q4_GDN_VSPLIT=2|4."""

    def __init__(self, q, hifi2=True):
        super().__init__(q, hifi2=hifi2)
        # Pack per-head dtb_aneg[0..Nv-1] into a tiny 1-page uint32 RM DRAM tensor
        self.da_dev = self.dtb_aneg_dev

    def forward_turbo(self, qkvzab, state: GDNBatchTurboState, meta: GDNBatchMeta, out_mc=None, vsplit=None, fast=None, lofi=None, dual_noc=None, v2=None, v3=None, opt3=None, fuse_kq=None, w4_vsplit=None):
        """Run ALL B streams in ONE 110-core generic_op (commits prev_keep in Phase C0 + verifies R rows!)."""
        use_v2_dnoc = (os.environ.get("Q4_GDN_BT_V2_DNOC", "0") == "1")
        use_v3 = (os.environ.get("Q4_GDN_BT_V3", "0") == "1") if v3 is None else bool(v3)
        use_opt3 = (os.environ.get("Q4_GDN_BT_OPT3", "1") == "1") if opt3 is None else bool(opt3)
        use_fuse_kq = (os.environ.get("Q4_GDN_BT_FUSE_KQ", "0") == "1") if fuse_kq is None else bool(fuse_kq)
        req_w4_vsplit = (os.environ.get("Q4_GDN_BT_W4_VSPLIT", "0") == "1") if w4_vsplit is None else bool(w4_vsplit)
        use_v2 = True if (use_v3 or use_v2_dnoc or use_opt3 or use_fuse_kq or req_w4_vsplit) else ((os.environ.get("Q4_GDN_BT_V2", "0") == "1") if v2 is None else bool(v2))
        _gf_env = os.environ.get("Q4_GDN_BT_FAST", "0").lower()
        use_fast = True if use_v2 else (((state.B >= 16 and state.R >= 4) if _gf_env == "auto" else (_gf_env == "1")) if fast is None else bool(fast))
        use_lofi = (os.environ.get("Q4_GDN_BT_LOFI", "0") == "1") if lofi is None else bool(lofi)
        use_dual_noc = True if use_v2_dnoc else (False if use_v2 else ((os.environ.get("Q4_GDN_BT_DUAL_NOC", "0") == "1") if dual_noc is None else bool(dual_noc)))
        q = self.q
        B, Nv, Nk, T = state.B, self.Nv, self.Nk, state.R
        M = B * T
        b_per_tile = 32 // T
        assert T in (1, 2, 4, 8) and (M % 32 == 0 or B < b_per_tile)
        ZT0, ACOL, BCOL, _, STF32 = q.layout
        assert STF32 == 0
        x_ncols = int(qkvzab.shape[-1]) // 32

        mc = out_mc if out_mc is not None else ttnn.L1_MEMORY_CONFIG
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, M, Nv * 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc
        )

        w_tot = B * Nv
        max_cores = self.grid.x * self.grid.y
        vs = resolve_vsplit(B, Nv, max_cores=max_cores, vsplit=vsplit)
        nc = 4 // vs
        n_groups = min(max_cores // vs, w_tot)
        full_waves = w_tot // n_groups
        rem_wave = w_tot % n_groups
        use_w4_vsplit = bool(
            req_w4_vsplit and use_v2 and (not use_v3) and (vs == 1)
            and (full_waves >= 1) and (rem_wave > 0) and (2 * rem_wave <= n_groups)
        )
        n_cores = n_groups * vs
        cores = [ttnn.CoreCoord(i % self.grid.x, i // self.grid.x) for i in range(n_cores)]
        crs = ttnn.num_cores_to_corerangeset(n_cores, self.grid, True)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        zero_inact = 1 if B < b_per_tile else 0

        rct = [Nk, Nv, ZT0, T, x_ncols, B, n_groups, zero_inact, vs] + acc(
            qkvzab, state.conv_hist0, state.conv_hist1, self.wpk5_rm, q.onw, out,
            state.delta_cache0, state.delta_cache1, meta.buf_d,
        )
        if use_dual_noc:
            rct = rct + acc(state.base_rec)
        wct = [Nv, ACOL, BCOL, T, x_ncols, B, n_groups, vs] + acc(
            state.base_rec, qkvzab, self.da_dev, state.delta_cache0, state.delta_cache1, meta.buf_d,
        )

        rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        xa = qkvzab.buffer_address()
        ch0a, ch1a = state.conv_hist0.buffer_address(), state.conv_hist1.buffer_address()
        wpa, onwa, oa = self.wpk5_rm.buffer_address(), q.onw.buffer_address(), out.buffer_address()
        dc0a, dc1a = state.delta_cache0.buffer_address(), state.delta_cache1.buffer_address()
        mta, reca, daa = meta.buf_d.buffer_address(), state.base_rec.buffer_address(), self.da_dev.buffer_address()

        phys = [self.mesh.worker_core_from_logical_core(c) for c in cores] if (vs > 1 or use_w4_vsplit) else None
        for grp in range(n_groups):
            if use_w4_vsplit:
                if grp < rem_wave:
                    w4_half, w4_item, n_items = 0, full_waves * n_groups + grp, full_waves + 1
                    w4_pc = phys[grp + rem_wave]
                elif grp < 2 * rem_wave:
                    w4_half, w4_item, n_items = 1, full_waves * n_groups + (grp - rem_wave), full_waves + 1
                    w4_pc = phys[grp - rem_wave]
                else:
                    w4_half, w4_item, n_items = 2, 0, full_waves
                    w4_pc = phys[grp]
            else:
                n_items = ((w_tot - 1 - grp) // n_groups) + 1
                w4_half, w4_item, w4_pc = 2, 0, None
            for s in range(vs):
                cid = grp * vs + s
                c = cores[cid]
                r_args = [grp, s, xa, ch0a, ch1a, wpa, onwa, oa, dc0a, dc1a, mta]
                if vs > 1:
                    peer_coords = []
                    for p in range(vs):
                        if p != s:
                            pc = phys[grp * vs + p]
                            peer_coords.extend([pc.x, pc.y])
                    while len(peer_coords) < 6:
                        peer_coords.extend([0, 0])
                    r_args.extend(peer_coords)
                if use_dual_noc:
                    r_args.append(reca)
                if use_w4_vsplit:
                    r_args.extend([n_items, w4_half, w4_item, w4_pc.x, w4_pc.y])
                rrt[c.x][c.y] = r_args
                w_args = [grp, s, reca, xa, daa, dc0a, dc1a, mta]
                if use_w4_vsplit:
                    w_args.extend([n_items, w4_half, w4_item])
                wrt[c.x][c.y] = w_args
                if use_w4_vsplit:
                    crt[c.x][c.y] = [n_items, s, w4_half]
                else:
                    crt[c.x][c.y] = [n_items, s] if use_v2 else [n_items]

        def kd(src, ct, rt, cfg, defs=None):
            return ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, src),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=ct, runtime_args=rt,
                config=cfg, defines=defs or [],
            )

        if use_lofi:
            fid = ttnn.MathFidelity.LoFi
        else:
            fid = ttnn.MathFidelity.HiFi2 if self.hifi2 else ttnn.MathFidelity.HiFi4
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)

        # Compact 32/34-CB L1 layout (< 940 KB total << 1.5 MB Blackhole L1!)
        db = 2 if (use_fast and (use_v2 or not use_dual_noc)) else 1
        db_smm = 2 if (use_fast or use_dual_noc) else 1
        CBS_BT = {
            0: (1, 0, 0),        # cb_ones (amortized)
            1: (3 + T, 0, 0),    # cb_q
            2: (4, 0, 0),        # cb_w
            3: (nc, 0, 0),       # cb_z (NC cols)
            4: (db, 0, 0),       # cb_a (2x double-buffered under Q4_GDN_BT_FAST=1)
            5: (db, 0, 0),       # cb_b
            6: (db, 0, 0),       # cb_dtb
            7: (db, 0, 0),       # cb_aneg
            8: (T * 4 * nc, 0, 0),  # cb_sn (exact cycle; S_0 ALWAYS at slot 0!)
            9: (nc, 0, 0),       # cb_onw (NC cols, amortized)
            10: (4, 1, 0),       # cb_scr (16 KB Writer staging)
            11: (2, 0, 0),       # cb_r2
            12: (db_smm * 4 * nc, 0, 0),  # cb_smm (2x 4xNC bf16 base_rec under FAST or DUAL_NOC)
            13: (T, 0, 0),       # cb_ypk
            14: (12, 0, 0),      # cb_y (8 + 4 = 12, full V conv for vs==0 conv_hist_out)
            15: (4, 1, 0),       # cb_qn8
            16: (nc, 0, 0),      # cb_out (NC cols)
            17: (2, 0, 0),       # cb_state (signal)
            18: (4, 1, 0),       # cb_kn8
            19: (8, 1, 0),       # cb_kqn (2x4)
            20: (2 * nc, 0, 0),  # cb_vrow (2xNC)
            21: (8, 1, 0),       # cb_kc (2x4)
            22: (6, 1, 0),       # cb_dq (2x3)
            23: (3, 1, 0),       # cb_gates8
            24: (2 * nc, 1, 0),  # cb_ot (2xNC)
            25: (nc, 1, 0),      # cb_kqs (NC cols)
            26: (T * nc, 1, 0),  # cb_u (exact cycle; u[0..T-1] wraps to slot 0!)
            27: (2, 1, 0),       # cb_scal (ALWAYS 2!)
            28: (nc, 1, 0),      # cb_o (local L1, NC cols)
            29: (4, 1, 0),       # cb_tmp
            30: (db * (6 + nc), 1, 0),  # cb_c0 (2x double-buffered under Q4_GDN_BT_FAST=1)
            31: (2, 1, 1),       # cb_beta (UnpackToDestFp32)
        }
        if use_v2:
            # WY-Chunked GDN V2 compact CB layout (~460 KB total << 1.5 MB L1!):
            # Double-buffered S_0 (cb_sn) & U (cb_u), zero per-tk S_t state updates!
            CBS_BT[8]  = (2 * 4 * nc, 0, 0)  # cb_sn (2x S_0 bf16, 64 KB @ NC=4)
            CBS_BT[19] = (3, 1, 0)           # cb_wy (0=D_{1:T}, 1=G_N, 2=G_B fp32)
            CBS_BT[20] = (1, 0, 0)           # cb_eye (I_T bf16, exact 0/1, amortized)
            CBS_BT[21] = (4, 1, 0)           # cb_kt (K^T[0..3] fp32)
            CBS_BT[22] = (2, 1, 0)           # cb_mat (0=N, 1=B fp32)
            CBS_BT[23] = (2, 1, 0)           # cb_gates8 (exact 2-tile cycle: 0=g_dec, 1=g_bet fp32!)
            CBS_BT[24] = (nc, 1, 0)          # cb_qs0 (Q @ S_0 fp32)
            CBS_BT[26] = (2 * nc, 1, 0)      # cb_u (2x U fp32, direct DMA to dc_out!)
            CBS_BT[31] = (1, 1, 1)           # cb_beta (beta[0..T-1] fp32, UnpackToDestFp32)
            CBS_BT[34] = (2, 1, 0)           # cb_m (WY inversion intermediate fp32)
            CBS_BT[35] = (1, 1, 0)           # cb_m2 (M = (I - N)^{-1} fp32)
        if use_v3:
            # 2-deep Reader/Writer pipeline (~580 KB total << 1.5 MB L1!):
            CBS_BT[1]  = (2 * (3 + T), 0, 0)  # cb_q (2x double-buffered)
            CBS_BT[2]  = (8, 0, 0)            # cb_w (2x 4)
            CBS_BT[3]  = (2 * nc, 0, 0)       # cb_z (2x NC)
            CBS_BT[14] = (24, 0, 0)           # cb_y (2x 12, pre-zeroed once at startup)
            CBS_BT[15] = (8, 1, 0)            # cb_qn8 (2x 4 fp32)
            CBS_BT[18] = (8, 1, 0)            # cb_kn8 (2x 4 fp32)
            CBS_BT[23] = (4, 1, 0)            # cb_gates8 (2x 2 fp32, exact 2-slot wrap!)
        if vs > 1 or use_w4_vsplit:
            CBS_BT[32] = (vs if vs > 1 else 2, 1, 1)  # cb_ss_in (FP32 + UnpackToDestFp32 for copy_tile!)
            CBS_BT[33] = (1, 1, 0)                    # cb_ss_out (FP32)
        if use_fuse_kq:
            CBS_BT[36] = (4, 1, 0)                    # cb_kq ([K(F0,F1); Q(F2,F3)] fp32)

        utd = [ttnn.UnpackToDestMode.Default] * 64
        cbs = []
        for idx, (nt, f32, u_) in CBS_BT.items():
            if u_:
                utd[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ps = FP32_TILE if f32 else BF16_TILE
            fmt = ttnn.float32 if f32 else ttnn.bfloat16
            cbs.append(ttnn.CBDescriptor(
                total_size=ps * nt, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=ps)],
            ))
        cc.unpack_to_dest_mode = utd

        sems = (
            [ttnn.SemaphoreDescriptor(id=sid, core_ranges=crs, initial_value=0) for sid in range(2)]
            if (vs > 1 or use_w4_vsplit) else []
        )
        v2def = (
            ([("GDN_BT_V2", "1")] if use_v2 else [])
            + ([("GDN_BT_V3", "1")] if use_v3 else [])
            + ([("GDN_BT_OPT3", "1")] if use_opt3 else [])
            + ([("GDN_BT_FUSE_KQ", "1")] if use_fuse_kq else [])
            + ([("GDN_BT_W4_VSPLIT", "1")] if use_w4_vsplit else [])
        )
        rdefs = ([("GDN_BT_DUAL_NOC", "1")] if use_dual_noc else []) + ([("GDN_BT_FAST", "1")] if use_fast else []) + v2def
        wdefs = ([("GDN_BT_DUAL_NOC", "1")] if use_dual_noc else []) + ([("GDN_BT_FAST", "1")] if use_fast else []) + v2def
        cdefs = ([("GDNQ_SIGMOID_GATE", "1")] if q.sigmoid_gate else []) + ([("GDN_BT_FAST", "1")] if use_fast else []) + v2def
        kernels = [
            kd("gdnq6c_bt_reader.cpp", rct, rrt, ttnn.ReaderConfigDescriptor(), defs=rdefs),
            kd("gdnq6c_bt_writer.cpp", wct, wrt, ttnn.WriterConfigDescriptor(), defs=wdefs),
            kd("gdnq6c_bt_compute.cpp", q.ct + [T, vs], crt, cc, defs=cdefs),
        ]
        io = [
            qkvzab, state.conv_hist0, state.conv_hist1, self.wpk5_rm, q.onw,
            state.base_rec, self.da_dev, state.delta_cache0, state.delta_cache1, meta.buf_d, out,
        ]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return out
