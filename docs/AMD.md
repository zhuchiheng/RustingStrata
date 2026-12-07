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

Prefill on a Qwen4 (`qwen4exp`) model uses the QSA gather kernel from 8K on; `STRATA_QSA_GATHER=N` moves that
threshold and `=0` keeps the tile sweep, the A/B side in the same binary. What the gather bought and what was tried
on top of it is in [VULKAN_QSA_GATHER.md](VULKAN_QSA_GATHER.md).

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

## HIP on this card: measured, and slower than Vulkan

The same RX 7900 XTX on Windows, `--backend hip`, ROCm 6.4.50101 (`amdhip64_6.dll` + `hiprtc0604.dll` from
`C:\Program Files\AMD\ROCm\6.4`). Both backends keep all experts on the card (10240/10240, 100% hit rate, 0 swaps),
so the numbers compare kernels, not placement. `--mtp 0` in the first table, one run per cell.

| | HIP | Vulkan | |
|---|---|---|---|
| prefill pp 512 | 1002 | 1096 | −9% |
| prefill pp 4096 | 2682-3219 | 2719 | +0-18% |
| prefill pp 16384 | 2571-2631 | 2267 | **+13-16%** |
| decode tg 32 | 75-80 | 132-133 | **−40%** |

With this fork's own serving flags (`--ctx 65536 --kv q4 --mtp 2`), HIP loses on both sides:

| | HIP | Vulkan | |
|---|---|---|---|
| prefill pp 4096 | 1462-1507 | 1920 | −22% |
| prefill pp 16384 | 1490-1498 | 1843 | −19% |
| decode tg 32 at 4K | 92-93 | 189 | **−51%** |
| decode tg 32 at 16K | 122-124 | 231 | **−47%** |

Dropping the draft head separates the cause from MTP: at `--kv q4 --mtp 0`, pp 4096, decode is **30.6** on HIP and
**126.3** on Vulkan (4.1x), against 77-80 on HIP at `--kv q8 --mtp 0`. So the q4 decode path is where HIP loses most,
and it is not the draft depth.

**The cause: the dedicated decode-attention kernels exist only at head_dim 128.** Qwen4-35B-A3B has
`attention.key_length` 256. Both quantized caches are affected:

- `kernels.cu:4836` `ink_attn_q8_hd128` (q8), which calls `ink_attn_scalar<128>`.
- `kernels.cu:4920` `ink_attn_128_q4` (q4), whose own comment says the block owns 128 key positions and its
  `constexpr int HD = 128` fixes the row layout.

Neither has a 256 counterpart (`grep -n "ink_attn_256" src/cuda/kernels.cu` finds none), so this model's decode
attention runs the generic path on both caches. That matches the shape of the numbers: q8 decode 77-80 against q4's
30.6 is the generic q4 dequant being slower per key, not a different kernel.

The first table's `--kv q8` prefill lead is real (13-16% at pp 16384, twice) and comes from the WMMA prefill path,
which `docs/HIP.md:87-91` shows on gfx1201 as well (turning WMMA off drops pp 8192 from 2647 to 1303).

So on this machine the split is: **Vulkan for serving** (q4 KV, long context, decode), and HIP only for a
prefill-heavy offline job, if one ever needs it.

Two things that are *not* the cause, checked so they need not be revisited:

- The `!STRATA_HIP` guard on `ATT_RUN_CP` (`kernels.cu:5790`) only matters for an f16 cache
  (`K_MODE == 0 && V_MODE == 0`); a quantized cache never takes that path on either backend.
- HIP does not override `verify_rows()` (`src/backend.rs:705` defaults to 4), so `k = k.min(3)`
  (`src/gpu_model.rs:852`) caps the draft depth at 3 against Vulkan's `TMAX - 1` = 16. That bites at `--mtp 4` and
  above, but not at this fork's `--mtp 2`, which is why the tables above use it.

### Getting HIP to start on Windows

Two things that are not obvious, both needed:

- The HIP SDK for Windows ships `amdhip64_6.dll` and `hiprtc0604.dll` under `C:\Program Files\AMD\ROCm\6.4\bin`.
  A cut-down ROCm tree that has `amdhip64_7.dll` but no `hiprtc*.dll` cannot run this backend: `hiprtc` compiles the
  kernels at run time and there is no fallback. Copying `hiprtc0604.dll`, `hiprtc-builtins0604.dll` and
  `amd_comgr0604.dll` from a matching install makes it work; **the version suffix must match the rest of the tree**.
  A 7.2 `hiprtc0702.dll` dropped into a 6.4 tree compiled kernels and then hung the GPU long enough for the AMD
  driver to report a timeout, with no 4101 event and no LiveKernelReport. Do not mix versions.
- The clang that `hiprtc` reaches through `PATH` decides how good the compiled code is. On this machine two ROCm
  6.4.50101 trees carried different clang builds (20.0.0git vs 21.0.0git); the 21.0.0git one compiled the same
  kernels to **7x slower prefill** (20.6 against 149.8 tok/s at pp 64). Point `PATH` at the install whose clang
  produced the numbers you expect.

```
set STRATA_HIP=C:\Program Files\AMD\ROCm\6.4\bin\amdhip64_6.dll
set STRATA_HIPRTC=C:\Program Files\AMD\ROCm\6.4\bin\hiprtc0604.dll
set STRATA_HIP_ARCH=gfx1100
set PATH=C:\Program Files\AMD\ROCm\6.4\bin;%PATH%
```

`docs/HIP.md` says every number in it was measured on an RX 9070 XT (gfx1201), and Qwen4-35B-A3B is not in its
model list. The tables above are the gfx1100 side of that gap.

## What to send in an issue

- GPU model, OS, driver and version (Mesa version on Linux).
- The output of `vulkaninfo --summary`.
- The full output of the failing command, including the first `vulkan:` line.
- If decode is slow, the output of this with the same model:

```bash
rustingstrata bench --model <file> --gpu --backend vulkan --pp 1024 --tg 128
```
