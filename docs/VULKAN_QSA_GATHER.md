# QSA gather prefill on Vulkan: what was tried and what it costs

`attn_prefill_gather` is the QSA sparse-attention prefill kernel: a query row attends only the cells its
`qsa_select` row lists, so the cost follows `idx_top_k` instead of the prompt depth. HIP has had it since #207 and it
is what keeps HIP prefill flat at depth. Vulkan had no launch (`has_qsa_gather` false) and kept the tile sweep.

A Vulkan shader and its launch were added on 2026-12-07 (`src/vulkan/shaders/attn_prefill_gather.comp`). This page
records what it bought, what was tried on top of it, and why the gap to HIP is still there, so the next attempt does
not repeat the three dead ends.

## What landed

One workgroup of 1024 threads (32 logical warps) covers 32 (head, query) tasks of one KV head, the same grouping as
`attn_prefill_tile.comp`; each task walks its own cell list and does one cell after another, one warp-lane dot product
a cell. K/V rows are read straight from global memory through `ldkv_k` / `ldkv_v`, because a cell list is not
contiguous and cannot be preloaded as a tile.

Measured on one RX 7900 XTX, Qwen4-35B-A3B (i1 IQ4_XS), `--ctx 409600 --kv q4 --mtp 2`, the same 93,082-token
request with 61 tool schemas (a DSH agent turn):

| path | prefill | decode |
|---|---:|---:|
| tile sweep (`STRATA_QSA_GATHER=0`) | 990.4 tok/s | 147.8 tok/s |
| gather | **1325.4 tok/s** | 145.8 tok/s |
| (HIP, for scale, before its own QSA work) | 2524 tok/s | ~100 tok/s |
| (HIP after `qsa_score_t` reached its launch path) | 2622 tok/s | ~70-100 tok/s |

`tests/vulkan_gather.rs` is the fp32 reference test, the counterpart of the HIP one: G 4/8/12/16, a later chunk
(step 40, so dense rows exercise `step`), and the gated variant. Max |diff| is 9e-9 for every group, against 7e-6 for
the f16 tile path on the same cells - the gather keeps fp32 dots throughout, so it is the more accurate of the two.

Prefill with the gather is flat in depth on Vulkan too (1179 / 1280 / 1234 / 1210 tok/s at 20K / 50K / 100K / 130K),
which is the property the kernel was added for.

## Three optimizations that made it slower

All three were built, compiled, passed the numerical test, and were measured on the same 93K request. All three were
reverted.

| change | prefill | vs the gather above | why it did not help |
|---|---:|---:|---|
| score 32 cells, then one softmax pass over the chunk (the shape of the CUDA kernel) | 1226.6 | **-7%** | 32 live scores cost registers and cut occupancy; `expf_` was not the bottleneck. Taken from CUDA, where the kernel is 128 threads over shared memory and compute-bound |
| keep the last 32 K/V rows of the group in shared memory (`key % 32` slot) | 1240.2 | **-6%** | the `barrier()` a 1024-thread workgroup pays per refresh costs more than the global load it saves |
| lower the gather threshold from 8K to 1 so short prompts use it too (`STRATA_QSA_GATHER=1`) | 1207.0 | **-9%** | below ~8K the tile sweep is simply faster: fewer cells to walk than the sweep's fixed cost |

The common lesson: **Vulkan prefill here is not bandwidth-bound in a way these changes address.** Two of the three
were attempts to reduce memory traffic and both were slower; the one that changed the arithmetic was slower too. The
8K threshold in `QSA_GATHER_MIN` is right as it stands.

## The score step: occupancy, not reads

`qsa_score.comp` walks every pooled block once per 8 query rows, and at 300K positions (65k blocks a row) that walk is
the bulk of a prefill chunk. The obvious fix is the one HIP took in #244 - `qsa_score_t` stages 64 rows and reads a
block once for all of them - so it was ported here twice, and both ports were slower:

| rows a workgroup | shared memory | prefill (262K prompt) | `qsa_sel` |
|---:|---:|---:|---:|
| **8 (current)** | 16 KB | **1147.5 tok/s** | **86.9 ms** |
| 16 | 32 KB | 1121.6 tok/s (**-2.3%**) | 100.7 ms |
| 64 (row in global memory, queries read per block) | ~0 | 1028 tok/s (-10%) | 1918 ms |

The AMD driver reports 32 KB of compute shared memory (the backend raises it to 48 KB), so **8 rows already uses half
of it**: a 16-row workgroup takes the whole 32 KB and only one workgroup fits a compute unit where two did. Halving
the pool reads does not pay for halving the parallelism. At 64 rows the queries no longer fit at all, so they are read
back from global memory once per block and the trade fails outright.

This is the same rule that made `qsa_select_g` and the 256-thread select losses on HIP: **QSA prefill here is a
throughput kernel whose performance is set by how many workgroups are in flight**, and every attempt to buy reuse with
shared memory or a wider block spent that occupancy. `STRATA_VK_QSA_ROWS` was not kept: the 16-row kernel it switched
to measured slower, so the switch and the kernel both came out.

The upstream prefill commits that landed after 1.7.0 (`1e2a52ccc` PLE rows on the rayon pool, `def4c40ab` one
embedding copied into the HC streams) are backend-agnostic and do apply here; measured on the same 262K prompt they
move Vulkan by about 2%, inside the run-to-run spread.

## Why HIP is still ~2.3x faster

It is the task mapping, not the memory access.

- HIP: one block of 128 threads is one (query, KV head). The query group G = nh / nkv is a **compile-time** template
  parameter, 32 cells of a wave are carried in `G * C` shared floats, and a warp holds 32 **cells** while the lanes
  of the epilogue hold 32 **heads**. `__syncthreads()` inside the per-row cell loop is legal because the block is one
  row.
- Vulkan as built: one warp holds 32 **tasks** and walks each one's cells serially, so a warp computes 32 dot products
  one after another where HIP's warp computes 32 at once.

Closing that gap needs the two parallelisms (32 cells, 32 heads) to share one workgroup's threads, which a 32-lane
warp cannot do on its own. Doing it the CUDA way needs a workgroup per query row with barriers inside the cell loop -
legal in CUDA, not in Vulkan: `barrier()` must be reached by the whole workgroup in uniform control flow, and the loop
bounds differ per row. The alternatives are a much larger workgroup (more threads idle for short lists) or repeated
dispatch (launch overhead per wave), neither of which was tried.

## If someone picks this up

- Measure with `STRATA_QSA_GATHER=0` in the same binary before and after every change; the switch exists for exactly
  that A/B and both sides read the same `sel` buffer.
- `tests/vulkan_gather.rs` is the guard rail: any rewrite must keep the 1e-4 ceiling against the fp32 reference, which
  the current kernel clears by four orders of magnitude.
- The DSH-shaped workload (93K prompt, 61 tool schemas, 900-token reply) is the one that matters for agent use: decode
  dominates there, and on this card Vulkan decodes 1.3-1.5x faster than HIP (126-136 against 70-100), so prefilling
  2.3x slower is often still the better trade.