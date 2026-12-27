# SPDX-License-Identifier: Apache-2.0
# fl_ccl4.py: Custom 1-program 4-card 2-link direct-EDM bidirectional multicast AllGather (Q4_TP4_FAST_CCL=1, default OFF).
import os
import torch
import ttnn

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
_SRC = os.path.join(_KDIR, "ring_ag4_dm.cpp")
_ROW0_SRC = os.path.join(_KDIR, "ring_ag4_row0_dm.cpp")
_SMALL_SRC = os.path.join(_KDIR, "ring_ag4_small_dm.cpp")
_BCAST4_RM_SRC = os.path.join(_KDIR, "bcast4_rm_dm.cpp")


class RingAG4:
    """Fast 1-program 4-card 2-link direct-EDM bidirectional mcast AllGather for [1, 1, M<=32, W] -> [1, 4, M<=32, W].

    Uses 4 worker cores ((0,0)..(3,0)):
      - Cores 0,1: Fwd links 0,1 (mcast start=1, range=3-r to r+1..3)
      - Cores 2,3: Bwd links 0,1 (mcast start=1, range=r   to 0..r-1)
      - 2 persistent zero-initialized L1 ping-pong output slots + 2 global semaphores (zero pre-barrier)
      - Partial-tile transfer (1024 B/tile = Face 0 + Face 1) when M <= 16, full 2048 B/tile when M > 16.
    """

    def __init__(self, mesh):
        self.mesh = mesh
        self.cores = [ttnn.CoreCoord(i, 0) for i in range(4)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.cores[0], self.cores[-1])])
        self.fids = [mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, r)) for r in range(4)]
        self.defines = ttnn.get_fabric_kernel_defines("Linear")
        grid = mesh.compute_with_storage_grid_size()
        self._all_cores_crs = all_cores = ttnn.num_cores_to_corerangeset(grid.x * grid.y, grid, row_wise=True)
        self.gsems = [ttnn.create_global_semaphore(mesh, all_cores, 0) for _ in range(2)]
        self.gsem_addrs = [ttnn.get_global_semaphore_address(g) for g in self.gsems]
        self.sem_nocs = [mesh.worker_core_from_logical_core(c) for c in self.cores]
        self._slots = {}  # (M, W, dtype_id) -> [out0, out1]
        self._seq = 0
        self._row0_stages = None
        self._fuse_slots = {}
        self._fuse_seq = 0
        self._fuse_cores = [ttnn.CoreCoord(9, i) for i in range(4)]
        self._fuse_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self._fuse_cores[0], self._fuse_cores[-1])])
        self._fuse_sem_nocs = [mesh.worker_core_from_logical_core(c) for c in self._fuse_cores]
        self._fuse_gsems = [ttnn.create_global_semaphore(mesh, all_cores, 0) for _ in range(2)]
        self._fuse_gsem_addrs = [ttnn.get_global_semaphore_address(g) for g in self._fuse_gsems]
        self._fuse_row0_stages = None
        self._small_seq = 0
        self._small_gsems = [ttnn.create_global_semaphore(mesh, all_cores, 0) for _ in range(2)]
        self._small_gsem_addrs = [ttnn.get_global_semaphore_address(g) for g in self._small_gsems]
        self._small_cores = [ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0)]
        self._small_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self._small_cores[0], self._small_cores[1])])
        self._small_cbs = [
            ttnn.CBDescriptor(
                total_size=2048, core_ranges=self._small_crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=2048)],
            ),
            ttnn.CBDescriptor(
                total_size=2 * 128, core_ranges=self._small_crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=128)],
            ),
        ]
        self._bcast_seq = 0
        self._bcast_gsems = [ttnn.create_global_semaphore(mesh, all_cores, 0) for _ in range(2)]
        self._bcast_gsem_addrs = [ttnn.get_global_semaphore_address(g) for g in self._bcast_gsems]
        self._bcast_cores = [ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0)]
        self._bcast_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self._bcast_cores[0], self._bcast_cores[1])])
        self._bcast_cbs_cache = {}
        self._rm_slots = {}
        self._rm_seq = 0
        self._rm_gsems = None
        self._rm_gsem_addrs = None
        self._cbs = [
            ttnn.CBDescriptor(
                total_size=2 * 4096,
                core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=4096)],
            ),
            ttnn.CBDescriptor(
                total_size=3 * 128,
                core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=128)],
            ),
            ttnn.CBDescriptor(
                total_size=4 * 2048,
                core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=2048)],
            ),
        ]
        self._fuse_cbs = [
            ttnn.CBDescriptor(total_size=2 * 4096, core_ranges=self._fuse_crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=4096)]),
            ttnn.CBDescriptor(total_size=3 * 128, core_ranges=self._fuse_crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=128)]),
            ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=self._fuse_crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=2048)]),
        ]

    def _get_outs(self, M: int, W: int, dtype):
        m8_half = (M <= 8) and (os.environ.get("Q4_AG4_M8_HALF", "0") == "1")
        half = M <= 16
        key = (M, W, str(dtype))
        pair = self._slots.get(key)
        if pair is None:
            z = torch.zeros(1, 4, M, W, dtype=torch.bfloat16)
            rep = ttnn.ReplicateTensorToMesh(self.mesh)
            mc_out = ttnn.DRAM_MEMORY_CONFIG if M > 32 else ttnn.L1_MEMORY_CONFIG
            pair = [
                ttnn.from_torch(z, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                memory_config=mc_out, mesh_mapper=rep),
                ttnn.from_torch(z, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                memory_config=mc_out, mesh_mapper=rep),
            ]
            self._slots[key] = pair
        return pair, (512 if m8_half else (1024 if half else 2048))

    def next_fuse_slot(self) -> int:
        slot = self._fuse_seq & 1
        self._fuse_seq += 1
        return slot

    def _get_fuse_outs(self, M: int, W: int, dtype):
        m8_half = (M <= 8) and (os.environ.get("Q4_AG4_M8_HALF", "0") == "1")
        half = M <= 16
        key = (M, W, str(dtype))
        pair = self._fuse_slots.get(key)
        if pair is None:
            z = torch.zeros(1, 4, M, W, dtype=torch.bfloat16)
            rep = ttnn.ReplicateTensorToMesh(self.mesh)
            pair = [
                ttnn.from_torch(z, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep),
                ttnn.from_torch(z, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep),
            ]
            self._fuse_slots[key] = pair
        return pair, (512 if m8_half else (1024 if half else 2048))

    def _get_fuse_row0_stages(self):
        if self._fuse_row0_stages is None:
            c2_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self._fuse_cores[0], self._fuse_cores[1])])
            mc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                ttnn.ShardSpec(c2_crs, (128, 64), ttnn.ShardOrientation.ROW_MAJOR),
            )
            self._fuse_row0_stages = [
                ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 256, 64]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc),
                ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 256, 64]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc),
            ]
            self._fuse_row0_gsems = [
                [ttnn.create_global_semaphore(self.mesh, self._all_cores_crs, 0) for _ in range(2)],
                [ttnn.create_global_semaphore(self.mesh, self._all_cores_crs, 0) for _ in range(2)],
            ]
            self._fuse_row0_cbs = self._fuse_cbs + [
                ttnn.CBDescriptor(total_size=128, core_ranges=self._fuse_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.uint32, page_size=128)]),
                ttnn.CBDescriptor(total_size=128, core_ranges=self._fuse_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=4, data_format=ttnn.uint32, page_size=128)]),
            ]
        return self._fuse_row0_stages

    def _get_row0_stages(self):
        if self._row0_stages is None:
            c2_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.cores[0], self.cores[1])])
            mc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                ttnn.ShardSpec(c2_crs, (128, 64), ttnn.ShardOrientation.ROW_MAJOR),
            )
            self._row0_stages = [
                ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 256, 64]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc),
                ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 256, 64]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc),
            ]
            self._row0_gsems = [
                [ttnn.create_global_semaphore(self.mesh, self._all_cores_crs, 0) for _ in range(2)],
                [ttnn.create_global_semaphore(self.mesh, self._all_cores_crs, 0) for _ in range(2)],
            ]
            self._row0_cbs = self._cbs + [
                ttnn.CBDescriptor(
                    total_size=128,
                    core_ranges=self.crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.uint32, page_size=128)],
                )
            ]
        return self._row0_stages

    def _call_row0(self, x):
        M, W = int(x.shape[2]), int(x.shape[3])
        assert M == 1 and W == 2048
        nt_rank = ((M + 31) // 32) * (W // 32)
        tx_half = nt_rank // 2
        loc_q = nt_rank // 4
        outs, _ = self._get_outs(M, W, x.dtype)
        stages = self._get_row0_stages()
        slot = self._seq & 1
        self._seq += 1
        out = outs[slot]
        st = stages[slot]
        gs_c0 = ttnn.get_global_semaphore_address(self._row0_gsems[slot][0])
        gs_c1 = ttnn.get_global_semaphore_address(self._row0_gsems[slot][1])

        in_dts = ttnn.get_device_tensors(x)
        out_dts = ttnn.get_device_tensors(out)
        st_dts = ttnn.get_device_tensors(st)
        acc = ttnn.TensorAccessorArgs(x).get_compile_time_args() + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(4):
            in_addr = in_dts[r].buffer_address()
            out_addr = out_dts[r].buffer_address()
            st_addr = st_dts[r].buffer_address()
            rr0, rr1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            tx_ranges = []
            for i, c in enumerate(self.cores):
                is_fwd = i < 2
                tx_range = (3 - r) if is_fwd else r
                tx_ranges.append(tx_range)
                tx_t0 = 0 if (i % 2 == 0) else tx_half
                loc_t0 = i * loc_q
                rr0[c.x][c.y] = [i, tx_t0, tx_half, loc_t0, loc_q, tx_range]
                tgt = self.sem_nocs[i % 2]
                mc_ = self.sem_nocs[i]
                rr1[c.x][c.y] = [i, tx_t0, tx_half, loc_t0, loc_q, tx_range, tgt.x, tgt.y, mc_.x, mc_.y]
            k0 = ttnn.KernelDescriptor(
                kernel_source=_ROW0_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs, compile_time_args=[0, nt_rank] + acc,
                runtime_args=rr0, common_runtime_args=[in_addr, out_addr, gs_c0, gs_c1, st_addr, r],
                config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=_ROW0_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs, compile_time_args=[1, nt_rank] + acc,
                runtime_args=rr1, common_runtime_args=[in_addr, out_addr, gs_c0, gs_c1, st_addr, r],
                defines=self.defines, config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k0, k1], semaphores=[], cbs=self._row0_cbs)
            for i, c in enumerate(self.cores):
                if tx_ranges[i] > 0:
                    dst_r = (r + 1) if i < 2 else (r - 1)
                    fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[dst_r], i % 2, prog, c)
                    prog.kernels[1].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog
        ttnn.generic_op([x, out, st], mesh_pd)
        return out

    def __call__(self, x):
        M, W = int(x.shape[2]), int(x.shape[3])
        if M == 1 and W == 2048 and os.environ.get("Q4_TP4_AG4_ROW0", "0") == "1" and x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT:
            return self._call_row0(x)
        assert W % 32 == 0 and (W // 32) % 4 == 0, f"RingAG4 requires W multiple of 128, got {x.shape}"
        assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT, (x.dtype, x.layout)
        nt_rank = ((M + 31) // 32) * (W // 32)
        tx_half = nt_rank // 2
        loc_q = nt_rank // 4

        outs, chunk_b = self._get_outs(M, W, x.dtype)
        slot = self._seq & 1
        self._seq += 1
        out = outs[slot]
        gsem_addr = self.gsem_addrs[slot]
        k_pkt = 2 if chunk_b == 512 else (4 if chunk_b == 1024 else 2)
        assert tx_half % k_pkt == 0, (tx_half, k_pkt)

        in_dts = ttnn.get_device_tensors(x)
        out_dts = ttnn.get_device_tensors(out)
        acc = ttnn.TensorAccessorArgs(x).get_compile_time_args() + ttnn.TensorAccessorArgs(out).get_compile_time_args()

        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(4):
            in_addr = in_dts[r].buffer_address()
            out_addr = out_dts[r].buffer_address()
            rr0, rr1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            tx_ranges = []
            for i, c in enumerate(self.cores):
                is_fwd = i < 2
                tx_range = (3 - r) if is_fwd else r
                exp_sem = r if is_fwd else (3 - r)
                tx_ranges.append(tx_range)
                tx_t0 = 0 if (i % 2 == 0) else tx_half
                loc_t0 = i * loc_q
                rr0[c.x][c.y] = [tx_t0, tx_half, loc_t0, loc_q, tx_range]
                nc = self.sem_nocs[i]
                rr1[c.x][c.y] = [tx_t0, tx_half, loc_t0, loc_q, tx_range, exp_sem, nc.x, nc.y]

            k0 = ttnn.KernelDescriptor(
                kernel_source=_SRC,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=[0, chunk_b, k_pkt, nt_rank] + acc,
                runtime_args=rr0,
                common_runtime_args=[in_addr, out_addr, gsem_addr, r],
                config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=_SRC,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=[1, chunk_b, k_pkt, nt_rank] + acc,
                runtime_args=rr1,
                common_runtime_args=[in_addr, out_addr, gsem_addr, r],
                defines=self.defines,
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k0, k1], semaphores=[], cbs=self._cbs)
            for i, c in enumerate(self.cores):
                if tx_ranges[i] > 0:
                    dst_r = (r + 1) if i < 2 else (r - 1)
                    link_idx = i % 2
                    fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[dst_r], link_idx, prog, c)
                    prog.kernels[1].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog

        ttnn.generic_op([x, out], mesh_pd)
        return out

    @staticmethod
    def alloc_small_out_l1(mesh, M: int, W: int, dtype=ttnn.uint32):
        c0_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
            ttnn.ShardSpec(c0_crs, (4 * M, W), ttnn.ShardOrientation.ROW_MAJOR),
        )
        return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 4, M, W]), dtype, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)

    def ag_small_rm(self, x, out):
        M, W = int(x.shape[2]), int(x.shape[3])
        row_b = W * 4  # uint32 / 4B per element
        assert row_b <= 2048 and M * row_b <= 65536, f"ag_small_rm requires row_b<=2048 and payload<=64KB, got {M}x{row_b}={M*row_b}"
        slot = self._small_seq & 1
        self._small_seq += 1
        gsem_addr = self._small_gsem_addrs[slot]
        in_dts = ttnn.get_device_tensors(x)
        out_dts = ttnn.get_device_tensors(out)
        acc = ttnn.TensorAccessorArgs(x).get_compile_time_args()
        c0 = self.sem_nocs[0]
        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(4):
            in_addr = in_dts[r].buffer_address()
            out_addr = out_dts[r].buffer_address()
            rr0, rr1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            tx_ranges = [3 - r, r]
            for i, c in enumerate(self._small_cores):
                is_fwd = 1 if i == 0 else 0
                rr0[c.x][c.y] = [tx_ranges[i], is_fwd]
                rr1[c.x][c.y] = [tx_ranges[i], is_fwd]
            cr = [in_addr, out_addr, gsem_addr, r, c0.x, c0.y]
            k0 = ttnn.KernelDescriptor(
                kernel_source=_SMALL_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._small_crs, compile_time_args=[0, M, row_b] + acc,
                runtime_args=rr0, common_runtime_args=cr, config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=_SMALL_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._small_crs, compile_time_args=[1, M, row_b] + acc,
                runtime_args=rr1, common_runtime_args=cr, defines=self.defines, config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k0, k1], semaphores=[], cbs=self._small_cbs)
            for i, c in enumerate(self._small_cores):
                if tx_ranges[i] > 0:
                    dst_r = (r + 1) if i == 0 else (r - 1)
                    fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[dst_r], 0, prog, c)
                    prog.kernels[1].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog
        ttnn.generic_op([x, out], mesh_pd)
        return out

    def bcast4_rm(self, buf, src_c0=None):
        """2-core ((0,0),(1,0)) 2-link direct-EDM Card-0 -> Cards 1..3 Linear multicast broadcast (start=1, range=3)
        for DRAM interleaved ROW_MAJOR tensors (e.g. raw u8 PLE 320/640 KB). Zero local copy on Card 0!
        If src_c0 is provided (e.g. a Card-0-only H2D buffer), Card 0 reads from src_c0 and multicasts into buf on Cards 1..3."""
        assert buf.layout == ttnn.ROW_MAJOR_LAYOUT, f"bcast4_rm requires ROW_MAJOR_LAYOUT, got {buf.layout}"
        elem_b = {
            ttnn.bfloat16: 2,
            ttnn.uint16: 2,
            ttnn.uint32: 4,
            ttnn.int32: 4,
            ttnn.float32: 4,
            ttnn.uint8: 1,
        }.get(buf.dtype, 2)
        W = int(buf.shape[-1])
        total_rows = 1
        for d in list(buf.shape)[:-1]:
            total_rows *= int(d)
        row_bytes = W * elem_b
        max_pkt = 4096
        cb0_page = ((min(row_bytes, max_pkt) + 63) // 64) * 64
        cbs = self._bcast_cbs_cache.get(cb0_page)
        if cbs is None:
            cbs = [
                ttnn.CBDescriptor(
                    total_size=4 * cb0_page,
                    core_ranges=self._bcast_crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=cb0_page)],
                ),
                ttnn.CBDescriptor(
                    total_size=3 * 128,
                    core_ranges=self._bcast_crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=128)],
                ),
            ]
            self._bcast_cbs_cache[cb0_page] = cbs

        slot = self._bcast_seq & 1
        self._bcast_seq += 1
        gsem_addr = self._bcast_gsem_addrs[slot]
        buf_dts = ttnn.get_device_tensors(buf)
        assert len(buf_dts) == 4, f"bcast4_rm requires 4-card mesh tensor for buf, got {len(buf_dts)}"
        dst_addr = buf_dts[1].buffer_address()
        assert buf_dts[2].buffer_address() == dst_addr and buf_dts[3].buffer_address() == dst_addr, (
            "bcast4_rm requires uniform MeshBuffer address across cards 1..3"
        )
        c0_src_addr = src_c0.buffer_address() if src_c0 is not None else buf_dts[0].buffer_address()
        acc = ttnn.TensorAccessorArgs(buf).get_compile_time_args()
        r_half = total_rows // 2
        splits = [(0, r_half), (r_half, total_rows - r_half)]

        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(4):
            is_sender = 1 if r == 0 else 0
            src_addr = c0_src_addr if r == 0 else buf_dts[r].buffer_address()
            cr = [src_addr, dst_addr, gsem_addr, is_sender]
            rr0, rr1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for i, c in enumerate(self._bcast_cores):
                r_start, r_cnt = splits[i]
                nc = self.sem_nocs[i]
                rr0[c.x][c.y] = [r_start, r_cnt]
                rr1[c.x][c.y] = [r_start, r_cnt, nc.x, nc.y]
            k0 = ttnn.KernelDescriptor(
                kernel_source=_BCAST4_RM_SRC,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._bcast_crs,
                compile_time_args=[0, row_bytes, max_pkt] + acc,
                runtime_args=rr0,
                common_runtime_args=cr,
                config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=_BCAST4_RM_SRC,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._bcast_crs,
                compile_time_args=[1, row_bytes, max_pkt] + acc,
                runtime_args=rr1,
                common_runtime_args=cr,
                defines=self.defines,
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k0, k1], semaphores=[], cbs=cbs)
            if is_sender:
                for i, c in enumerate(self._bcast_cores):
                    if splits[i][1] > 0:
                        fa = ttnn.setup_fabric_connection(self.fids[0], self.fids[1], i, prog, c)
                        prog.kernels[1].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog

        ttnn.generic_op([buf, buf], mesh_pd)
        return buf

    def _get_rm_outs(self, M_loc: int, W: int):
        key = (int(M_loc), int(W))
        pair = self._rm_slots.get(key)
        if pair is None:
            rep = ttnn.ReplicateTensorToMesh(self.mesh)
            z = torch.zeros(1, 1, 4 * M_loc, W, dtype=torch.int32)
            pair = [
                ttnn.from_torch(z, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep),
                ttnn.from_torch(z, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep),
            ]
            self._rm_slots[key] = pair
        if self._rm_gsems is None:
            self._rm_gsems = [ttnn.create_global_semaphore(self.mesh, self._all_cores_crs, 0) for _ in range(2)]
            self._rm_gsem_addrs = [ttnn.get_global_semaphore_address(g) for g in self._rm_gsems]
        return pair

    def ag_rm_u32(self, x, out=None):
        """4-core 2-link direct-EDM bidirectional multicast AllGather for [1, 1, M_loc, 512] uint32 RM -> [1, 1, 4*M_loc, 512] uint32 RM.

        Reuses ring_ag4_dm.cpp (CHUNK_B=2048, K_PKT=2) directly on 2048-B DRAM interleaved RM pages (handles 16/32/64/128 KB/card!).
        """
        assert x.layout == ttnn.ROW_MAJOR_LAYOUT and x.dtype == ttnn.uint32, (x.layout, x.dtype)
        M_loc, W = int(x.shape[2]), int(x.shape[3])
        assert W == 512 and M_loc >= 4 and (M_loc % 4 == 0), f"ag_rm_u32 requires W==512 and M_loc%4==0, got {x.shape}"
        nt_rank = M_loc
        tx_half = nt_rank // 2
        loc_q = nt_rank // 4
        k_pkt = 2
        assert tx_half % k_pkt == 0, (tx_half, k_pkt)

        pair = self._get_rm_outs(M_loc, W)
        slot = self._rm_seq & 1
        self._rm_seq += 1
        if out is None:
            out = pair[slot]
        gsem_addr = self._rm_gsem_addrs[slot]

        in_dts = ttnn.get_device_tensors(x)
        out_dts = ttnn.get_device_tensors(out)
        assert len(in_dts) == 4 and len(out_dts) == 4, (len(in_dts), len(out_dts))
        out_addr0 = out_dts[0].buffer_address()
        assert all(d.buffer_address() == out_addr0 for d in out_dts), "ag_rm_u32 requires uniform MeshBuffer address for out"
        acc = ttnn.TensorAccessorArgs(x).get_compile_time_args() + ttnn.TensorAccessorArgs(out).get_compile_time_args()

        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(4):
            in_addr = in_dts[r].buffer_address()
            out_addr = out_dts[r].buffer_address()
            rr0, rr1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            tx_ranges = []
            for i, c in enumerate(self.cores):
                is_fwd = i < 2
                tx_range = (3 - r) if is_fwd else r
                exp_sem = r if is_fwd else (3 - r)
                tx_ranges.append(tx_range)
                tx_t0 = 0 if (i % 2 == 0) else tx_half
                loc_t0 = i * loc_q
                rr0[c.x][c.y] = [tx_t0, tx_half, loc_t0, loc_q, tx_range]
                nc = self.sem_nocs[i]
                rr1[c.x][c.y] = [tx_t0, tx_half, loc_t0, loc_q, tx_range, exp_sem, nc.x, nc.y]

            k0 = ttnn.KernelDescriptor(
                kernel_source=_SRC,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=[0, 2048, k_pkt, nt_rank] + acc,
                runtime_args=rr0,
                common_runtime_args=[in_addr, out_addr, gsem_addr, r],
                config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=_SRC,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=[1, 2048, k_pkt, nt_rank] + acc,
                runtime_args=rr1,
                common_runtime_args=[in_addr, out_addr, gsem_addr, r],
                defines=self.defines,
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k0, k1], semaphores=[], cbs=self._cbs)
            for i, c in enumerate(self.cores):
                if tx_ranges[i] > 0:
                    dst_r = (r + 1) if i < 2 else (r - 1)
                    link_idx = i % 2
                    fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[dst_r], link_idx, prog, c)
                    prog.kernels[1].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog

        ttnn.generic_op([x, out], mesh_pd)
        return out
