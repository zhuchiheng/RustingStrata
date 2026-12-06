# AMD GPUs

An AMD card runs on Vulkan or on HIP. Without `--backend`, a machine without CUDA opens Vulkan.

| Backend | Flags | Needs |
|---|---|---|
| Vulkan | `--gpu --backend vulkan` | Vulkan 1.3 driver, subgroup size 32 or a fixed subgroup size 64 |
| HIP (experimental) | `--gpu --backend hip` | ROCm and an RDNA card. See [HIP.md](HIP.md). |

On an integrated GPU (Strix Halo), HIP with `STRATA_MAP_EXPERTS=1` prefills about 25% faster and Vulkan decodes faster (44 against 39 tok/s on Qwen4) but locks the experts in RAM, which HIP does not. See [Integrated GPUs](HIP.md#integrated-gpus).

Vulkan on AMD is known from user reports only: RX 9070 XT on Linux with RADV, and on Windows with AMD's driver. The
wave64 path was tested on Radeon VII (Vega 20) with RADV Mesa 26.0.8. Expect problems. Tested cards are in
[SUPPORTED_GPUS.md](SUPPORTED_GPUS.md). The README benchmarks are from an NVIDIA RTX 3060.

`--chunk 0` prefills token by token. It is slower, and agrees more closely with the CPU reference at near ties.

## What the driver offers

`STRATA_VERBOSE=1` prints one line with what the driver has:

```
vulkan: AMD Radeon RX 9070 XT (radv Mesa 26.2.5), device-coherent memory yes, cooperative matrix f16 yes int8 no, conditional rendering yes
```

- `device-coherent memory` must be `yes` when not all experts fit in VRAM.
- `cooperative matrix` speeds up prefill. `int8 no` is normal on RDNA.
- `conditional rendering`: with `no`, a slow CPU expert worker is an error.

Current builds add `int8 dot product` and `maxComputeSharedMemorySize` to the line.

## Known issues

| Symptom | What to do |
|---|---|
| Slow decode with experts on the CPU, and hundreds of `worker stalls` at the end of the run | Look for the `no VK_AMD_device_coherent_memory` warning at start. A few stalls on a busy CPU are normal. |
| The GPU resets during a long prefill | Halve `STRATA_VK_ATTN_BUDGET`, or lower `--chunk`. amdgpu resets a job that runs for more than 10 s. |
| `the forward pass produced NaN or infinite logits` | Rerun with `STRATA_NAN_TRACE=1` and attach the output. Seen once on Qwen3-Next 80B with a 15K prompt. |
| A split over two cards (`--device 0,1`) is slower than expected | amdgpu clocks a waiting card down. The command below took one report from 44 to 57 tok/s decode. |
| Load fails for lack of VRAM | Lower `--ctx`, use `--kv q8`, or lower `--chunk`. |

```bash
# "device-coherent memory no": send this output
vulkaninfo | grep -i coherent
# two cards: as root, for each card ("auto" restores the default)
echo high > /sys/class/drm/cardN/device/power_dpm_force_performance_level
```

## Switches for testing

Environment variables. If one of them makes a problem go away, say which one in the issue.

| Variable | What it does |
|---|---|
| `STRATA_VK_NO_COOP` | No cooperative matrices. |
| `STRATA_VK_ATTN_BUDGET=N` | Query-key pairs of prefill attention per submit. Default 268435456 with cooperative matrices, 33554432 without. `0` turns slicing off. |
| `STRATA_VK_DP_OLD` | The old per-query prefill attention fallback instead of the tiled one. |
| `STRATA_VK_NO_COND` | No conditional rendering. |
| `STRATA_VK_DP4=0` or `1` | Float GEMM (`0`) or int8 dot-product GEMM (`1`) on a card without int8 cooperative matrices. |
| `STRATA_VK_NO_TQ` | No separate transfer queue for expert uploads. |
| `STRATA_VK_PRIORITY=low` | Runs the compute queue at low priority, so the desktop on the same GPU stays smooth (`medium`, `high` also work). Needs a driver with queue priorities. |
| `STRATA_VK_SMEM_LIMIT=49152` | Treats the device as allowing this much workgroup shared memory. |
| `radv_device_coherent_memory=false` | Undoes the RADV option RustingStrata sets. RADV hides device-coherent memory on RDNA4 (RX 9000) without it. |

- A card without cooperative matrices (RDNA2 and older) prints `prefill attention: tiled`.
- `STRATA_VK_DP4` defaults to int8 when the card has int8 dot products in hardware, and always on RADV. Vega 10
  (gfx900) on the AMD proprietary driver takes the float GEMM, about 11x faster there. On RADV, a Vega 64 hung in
  long agentic runs with the float GEMM.
- `STRATA_VK_SMEM_LIMIT`: the AMD proprietary driver reports 32768 on an RX 9070 XT although the card has 64 KB.
  RustingStrata raises that to 49152 itself. Never set it above what the card has.

## RX 7900 XTX on Windows over OCuLink

One RX 7900 XTX (gfx1100, 24 GB) behind an OCuLink x4 eGPU on Windows 11, Ryzen 7 8845H, 32 GB LPDDR5X. Reported by
[zhuchiheng](https://github.com/zhuchiheng/RustingStrata); Vulkan backend, AMD driver. The model is Qwen4-35B-A3B
(uncensored i1 IQ4_XS, 28.9 GB, MTP head in `blk.40`), served with

```
rustingstrata serve --model Qwen4-35B-A3B-i1-IQ4_XS.gguf --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf \
  --gpu --ctx 409600 --kv q4 --mtp 2 --vram-margin 0 --alias qwen4-35b-a3b --no-webui
```

`--kv q4` is what makes 400K context fit: f16 KV needs 8000 MB there and pushes ~3400 experts to host memory (decode
falls to 30-60 tok/s), q4 needs 2250 MB and all 10496 experts stay on the card (16752 MB, 22.3 GB total). Measured:

| Case | Result |
|---|---|
| 200-token reply, 30-token prompt | 188 tok/s decode |
| Same prompt, first request after load | 87 tok/s (expert placement still adapting) |
| 19K-token prompt, cold | 1639 tok/s prefill |
| 19K-token prompt, fully cached | 174-179 tok/s decode, MTP 62-64% accepted |
| 67K-token prompt, cold | 991 tok/s prefill, 116.5 tok/s decode, MTP 71% accepted |
| Image prompt after a cached system prompt | works; the cached states made with the draft head are dropped |

Five upstream commits after v1.5.2 change the numbers above; measured on the same card, same prompt, same flags, one
sample each, old = v1.5.2 plus this fork's Windows/HIP build fixes:

| | old | with the five |
|---|---|---|
| 19K prompt, fully cached, decode | 164.9 / 155.2 tok/s | 173.7 / 178.6 tok/s |
| MTP accepted there | 54.8% / 48.6% | 62.1% / 64.5% |
| 67K prompt, prefill | 1175 tok/s | 991 tok/s |
| 67K prompt, decode | 102.1 tok/s | 116.5 tok/s |

The commits: `59ffb7bf9` (fills the hyper-connection draft head in the chunked prefill: decode after a long prompt up,
prefill down), `92beefe2d` (an image prompt that drops the draft head also drops the cached states made with it),
`2dbdb3235` (read-ahead on Windows through `PrefetchVirtualMemory`: `madvise` was a no-op there), `7bb105c99`
(`STRATA_ATT_GQA_MIN`), `ccf5e8307` (a 500 logs its error).

## What to send in an issue

- GPU model, OS, driver and version (Mesa version on Linux).
- The output of `vulkaninfo --summary`.
- The full output of the failing command, including the first `vulkan:` line.
- If decode is slow, the output of this with the same model:

```bash
rustingstrata bench --model <file> --gpu --backend vulkan --pp 1024 --tg 128
```
