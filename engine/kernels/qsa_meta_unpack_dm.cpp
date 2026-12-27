// SPDX-License-Identifier: Apache-2.0
// qsa_meta_unpack_dm.cpp: 1-core on-device unpack of coalesced QSA step metadata packet!
// Input pack_d: [1, 1, 1, PACK_WORDS] uint32 RM in DRAM:
//   [0 .. POS_W-1]                   -> pos_all_d  [1, 1, 1, POS_W] uint32 RM
//   [POS_W .. POS_W+VLEN_W-1]        -> vlen_all_d [1, 1, 1, VLEN_W] uint32 RM
//   [POS_W+VLEN_W .. +M-1]           -> curpos_gather [M] int32 RM (and optional N_SL slices of 64 int32!)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t PACK_BYTES = get_compile_time_arg_val(0);
    constexpr uint32_t POS_BYTES  = get_compile_time_arg_val(1);
    constexpr uint32_t VLEN_BYTES = get_compile_time_arg_val(2);
    constexpr uint32_t CP_BYTES   = get_compile_time_arg_val(3);
    constexpr uint32_t N_SL       = get_compile_time_arg_val(4);

    constexpr auto pk_a = TensorAccessorArgs<5>();
    constexpr auto po_a = TensorAccessorArgs<pk_a.next_compile_time_args_offset()>();
    constexpr auto vl_a = TensorAccessorArgs<po_a.next_compile_time_args_offset()>();
    constexpr auto cp_a = TensorAccessorArgs<vl_a.next_compile_time_args_offset()>();
    constexpr auto sl_a = TensorAccessorArgs<cp_a.next_compile_time_args_offset()>();

    const auto pk = TensorAccessor(pk_a, get_common_arg_val<uint32_t>(0), PACK_BYTES);
    const auto po = TensorAccessor(po_a, get_common_arg_val<uint32_t>(1), POS_BYTES);
    const auto vl = TensorAccessor(vl_a, get_common_arg_val<uint32_t>(2), VLEN_BYTES);
    const auto cp = TensorAccessor(cp_a, get_common_arg_val<uint32_t>(3), CP_BYTES);

    const uint32_t buf = CircularBuffer(0).get_write_ptr();
    noc_async_read(pk.get_noc_addr(0), buf, PACK_BYTES);
    noc_async_read_barrier();

    const uint32_t off_vlen = POS_BYTES;
    const uint32_t off_cp   = POS_BYTES + VLEN_BYTES;

    noc_async_write(buf,            po.get_noc_addr(0), POS_BYTES);
    noc_async_write(buf + off_vlen, vl.get_noc_addr(0), VLEN_BYTES);
    noc_async_write(buf + off_cp,   cp.get_noc_addr(0), CP_BYTES);
    for (uint32_t s = 0; s < N_SL; s++) {
        const auto sl = TensorAccessor(sl_a, get_common_arg_val<uint32_t>(4u + s), 256u);
        noc_async_write(buf + off_cp + s * 256u, sl.get_noc_addr(0), 256u);
    }
    noc_async_write_barrier();
}
