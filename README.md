# moatgate-plugin-qwen38-flash-next

A [Moatgate](https://github.com/exit-the-moat/moatgate) plugin for **Qwen3.8-Flash-Next** (125B MoE + 51B N-gram PLE, 6B active, 48 layers = 36 GDN linear attention + 12 QSA sparse full-attention with Lightning Indexer, 512 experts top-10 + shared, DFlash2 speculative decoding + FP8 Paged-KV + `bf4`/`bf4_bf8` universal cache) on 4 Tenstorrent Blackhole p150a cards.

## Verified 4× p150a Topologies

| Topology | Quant | Resident / Free Before KV | Shared Paged KV Pool (`SERVE_MAX_CTX=auto`) | GSM-60 | Cold NIAH (8.5k–233k) | Prefix Cache (32k / 233k) |
| --- | --- | --- | --- | --- | --- | --- |
| `4card` | `bf4_bf8` (Lossless) | `31.91 / 34.06 GiB` (`3.2 GiB` headroom) | Up to **`958k`** tokens | **59/60 (98.3%)** | **5/5 (100%)** | `5.02× / 17.9×` |
| `4card-bf4` | `bf4` (Pure Turbo) | **`20.53 GB/card`** (`11.10 GiB/card` free) | **`1.13M` tuned (`3.2 GiB` headroom) · `1.27M` aggressive (`2.2 GiB`)** *(~1.2M practical; ~1.5M ceiling)* | **59/60 (98.3%)** | **5/5 (100%)** | `5.12× / 18.1×` |

- **Why `4card-bf4` reaches ~1.2M shared paged KV:** Because 36 of 48 layers use constant-size GDN recurrent state, a full 262,144-token KV context costs only **`1.83 GiB/card` (`~7.32 KiB/token`)**. With `11.10 GiB/card` free in native `bf4`, `SERVE_MAX_CTX=auto` scales cleanly to **`1.13M` tokens** at default `SERVE_DRAM_HEADROOM_GB=3.2` (or **`1.27M` tokens** at `SERVE_DRAM_HEADROOM_GB=2.2`, `SERVE_MAX_CTX_CAP=1310720`).
- **Turbo Prefill (`4card-bf4`):** **`10,730 tok/s`** at `8k` (`0.76 s`) · **`7,591 tok/s`** at `256k` (`33.72 s`, down from `54.59 s` dense).

## Certified Default-ON Multi-Stream Decode (`4card-bf4`, 4× p150a)

| Concurrency | `8k` Context (Total / Per-Stream) | `250k–256k` Context (Total / Per-Stream) | Role |
| --- | ---: | ---: | --- |
| `B=1` (`R=8`) | **`174.0 tok/s`** (peak `184.9`) | **`155.2 tok/s`** (peak `163.8`) | Single interactive coder |
| `B=4` (`R=8`) | **`441 tok/s` (`110.2 ps`)** | **`439 tok/s` (`109.8 ps`)** | Flat 8k→250k small team |
| `B=24` (`R=8`) | **`1,618 tok/s` (`67.4 ps`)** | **`1,455 tok/s` (`60.6 ps`)** | Practical **1.2M KV** sweet spot |
| `B=32` (`R=8`) | **`1,755.2 tok/s` (`54.9 ps`)** | **`1,696.1 tok/s` (`53.0 ps`)** | Peak (`>50 tok/s/stream` @ 250k) |

- Traced Plain `M=1` non-speculative baseline (`4card-bf4`): **`35.80 tok/s`** (`27.93 ms/tok`) → **`3.59×`–`4.86×`** speculative speedup with `incoai/Qwen3.8-Flash-Next-DFlash2`.
- **Models (not bundled):** `Qwen/Qwen3.8-Flash-Next-FP8` (Apache-2.0, `185.6 GB`) + `incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0, `1.21 GB`).
- **License:** Plugin source code is licensed under the **Moatgate Personal Use License (v1.1)** — see [LICENSE](LICENSE).

Test in fake mode: `pytest -q tests/fake`.
