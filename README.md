# moatgate-plugin-qwen38-flash-next

A [Moatgate](https://github.com/exit-the-moat/moatgate) plugin for **Qwen3.8-Flash-Next** (125B MoE + 51B N-gram PLE, 6B active, 48 layers, 512 experts top-10 + shared, DFlash2 speculative decoding + FP8 Paged-KV + `bf4`/`bf4_bf8` universal cache) on 4 Tenstorrent Blackhole p150a cards.

## Verified 4× p150a Topologies

| Topology | Quant | DRAM / card | Context | GSM-60 | DF2 Decode (agg / med / peak) | Mean AL | Cold HTTP Prefill (34k–233k) | Cold NIAH (8.5k–233k) | Prefix Cache (32k / 233k) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `4card` | `bf4_bf8` (Lossless) | `31.91 / 34.06 GiB` | `262,144` | **59/60 (98.3%)** | `95.48* / 118.09 / 167.14 tok/s` | `3.17` | `4,421–5,344 tok/s` (`45.6s @ 233k`) | **5/5 (100%)** | `5.02× / 17.9×` |
| `4card-bf4` | `bf4` (Pure Turbo) | `25.94 / 34.06 GiB` | `262,144` | **59/60 (98.3%)** | **`128.57 / 127.63 / 155.51 tok/s`** | `3.11` | **`4,567–5,360 tok/s`** (`45.3s @ 233k`; `8,889 tok/s` raw 8k kernel) | **5/5 (100%)** | `5.12× / 18.1×` |

- `*` On `4card` (`bf4_bf8`), GSM items 2–5 hit initial host NVMe PLE shard faults (`22–43 tok/s`); warm decode sustained `114–167 tok/s` (`118.09 tok/s` median, `167.14 tok/s` peak).
- Traced Plain M=1 non-speculative baseline (`4card-bf4`): **`35.80 tok/s`** (`27.93 ms/tok`) → **`3.59×` agg / `4.34×` peak** speculative speedup with `incoai/Qwen3.8-Flash-Next-DFlash2` (`160.8 tok/s` direct Fibonacci).
- Models: `Qwen/Qwen3.8-Flash-Next-FP8` (Apache-2.0, 185.6 GB) + `incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0, 1.21 GB).

Test in fake mode: `pytest -q tests/fake`.
