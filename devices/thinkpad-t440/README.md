# ThinkPad T440 — Specialized LFM3-1.7B Engine

A self-contained, zero-dependency (libc/libm/pthread) single-file C inference engine ([`lfm3.c`](lfm3.c)) tuned specifically for running **`LiquidAI/LFM3-1.7B-GGUF:QAD-Q4_0`** on a Lenovo ThinkPad T440, with a built-in streaming chat REPL (**thinking enabled by default to max**).

## Quick start

```sh
make              # builds bin/lfm3 (gitignored)
make run          # interactive chat REPL (thinking=max, spec=on, sparse=0.08, down=0.07)
make bench        # pp128 / tg32 / spec4 benchmark
```

CLI flags & REPL commands:
- Flags: `[model.gguf]`, `--bench`, `--prompt "..."`, `--temp <f>`, `--max-tokens <n>`, `--no-think`, `--no-spec`, `--sparse <f>` (`ffn_up` threshold, `0` = dense), `--down-thr <f>` (`ffn_down` block threshold, `0` = dense).
- REPL commands: `/reset`, `/think`, `/spec`, `/sparse <f>`, `/down <f>`, `/temp <f>`, `/bench`, `/quit`.
- Tip for benchmarking on Linux: `sudo cpupower frequency-set -g performance`.

---

## Device Profile & Baseline Microbenchmarks

- **Machine:** Lenovo ThinkPad T440 (`Subsystem 220c`)
- **CPU:** Intel Core i5-4300U (Haswell, 2 physical cores / 4 threads, 15W TDP, `AVX2` + `FMA` + `F16C`, no `AVX-VNNI`)
  - **Topology:** `core 0 = {cpu0, cpu1}`, `core 1 = {cpu2, cpu3}`
- **RAM:** 7.6 GiB total (~5.5 GiB available) + 3.8 GiB swap, **single-channel DDR3L-1600**
- **iGPU:** Intel Haswell-ULT (`8086:0a16`, HD Graphics 4400, Gen 7.5, 20 EUs)
  - Supports Vulkan 1.2 (`hasvk`), OpenGL 4.6 (`crocus`), VA-API 1.24 (`i965`).
  - **No Intel Level Zero / `intel-compute-runtime` support** (NEO / `ocloc` require Gen 12+ Tiger Lake & newer), and shares the same ~9 GB/s DDR3L bus as the CPU.

### Raw CPU & Memory Microbenchmarks

```text
RAM read (1T):       9.06 GB/s
RAM read (2T):       9.01 GB/s
RAM read (4T):       7.72 GB/s
AVX2 FMA FP32 (1T):  61.60 GFLOP/s
AVX2 FMA FP32 (2T): 118.77 GFLOP/s
AVX2 FMA FP32 (4T): 199.93 GFLOP/s
```

- **Hard dense TG ceiling:** `LFM3-1.7B-QAD-Q4_0` is ~1.05 GB → `9.06 GB/s / 1.05 GB ≈ 8.6 tok/s` (without weight skipping or speculation).
- 1–2 physical cores already saturate single-channel DDR3L; 4 threads help only when compute-bound (prefill & batch speculative verification).

---

## Research & Optimization Log

Every optimization below was driven by profiling and microbenchmarks on this exact laptop.

### 1. Baseline profile (`xellm` `-t 2` / `-t 1`)
Profiling `xellm` on `LFM3-1.7B-QAD-Q4_0` exposed an unexpected bottleneck:
- **`-t 2` (`4.04 tok/s`, `247.4 ms/tok`):** all 24 transformer layers combined took **94.2 ms** (~8.7 GB/s), while the tied **`Q6_K` LM head** (`token_embd.weight`, `128,000 × 2,048`, 215 MiB) took **151.5 ms (61.3% of total TG!)** — only 1.42 GB/s because unpacking `Q6_K`'s split `ql`/`qh` bitfields is compute-bound on Haswell AVX2.
- **`-t 1` (`2.75 tok/s`, `363.0 ms/tok`):** LM head took **257.0 ms (70.8%)**.

### 2. Coarse-to-fine LM head (`151.5 ms → 15.4 ms`, **~9.8× faster**)
- At load time (~1s on 4T), repack `token_embd.weight` (`Q6_K`) into a **140.6 MiB `Q4_0` (`q4_8row`)** screening matrix in the hugepage arena, keeping the original `Q6_K` tensor mmap'd.
- **Stage 1 (~14.55 ms):** Score all 128,000 rows in `Q4_0 × Q8_0` at ~9.5 GB/s.
- **Stage 2 (~0.82 ms):** Select the **top-128** candidates (`0.1%` of vocab) in one linear pass and re-score only those 128 rows against the **exact mmap'd `Q6_K` weights** in `F32`, overwriting `logits[id]`.
- Preserves exact `Q6_K` logits for greedy and top-k/top-p sampling at a fraction of the cost.

Quantization blocks of 32 run along the **`E = 2,048` dot-product axis** (64 blocks/row), while `q4_8row` packs **8 consecutive vocab rows** together per block so one 256-bit YMM register computes 8 logits in parallel:

```text
  Hidden vector h (E = 2,048 floats -> 64 Q8_0 blocks of 32 int8s):
                  ◄────────────────────── E = 2,048 (64 blocks of 32) ──────────────────────►
                  ┌────────┬────────┬────────┬───      ───┬────────┐
             h =  │ X[0]   │ X[1]   │ X[2]   │    ...     │ X[63]  │  each X[b] = 32 int8 + 1 f32 scale
                  └────────┴────────┴────────┴───      ───┴────────┘
                      │        │        │                     │       (elementwise block dot products,
                      ▼        ▼        ▼                     ▼        summed across b = 0..63)
  LM Head W (V = 128,000 rows x E = 2,048 cols):
          ▲       ┌────────┬────────┬────────┬───      ───┬────────┐
          │ row 0 │ blk 0  │ blk 1  │ blk 2  │    ...     │ blk 63 │ ──► logit[0]
          │ row 1 │ blk 0  │ blk 1  │ blk 2  │    ...     │ blk 63 │ ──► logit[1]
          │  ...  │  ...   │  ...   │  ...   │            │  ...   │        :         } packed 8 rows together
          │ row 7 │ blk 0  │ blk 1  │ blk 2  │    ...     │ blk 63 │ ──► logit[7]     } in q4_8row (1 YMM)
  V = 128,000     ├────────┼────────┼────────┼───      ───┼────────┤
          │ row 8 │ blk 0  │ blk 1  │ blk 2  │    ...     │ blk 63 │ ──► logit[8]
          │  ...  │  ...   │  ...   │  ...   │            │  ...   │
          ▼ 127999│ blk 0  │ blk 1  │ blk 2  │    ...     │ blk 63 │ ──► logit[127999]
                  └────────┴────────┴────────┴───      ───┴────────┘
                  └─ 32 ─┘
                  1 Q4_0 block = 32 x 4-bit weights (16 B) + 1 fp16 scale (2 B) = 18 B
```

### 3. `MADV_HUGEPAGE` + 2 MiB-aligned weight arena
- All repacked weights (927.9 MiB total, 0% bloat vs raw `Q4_0` + 140.6 MiB coarse LM head) live in a single 2 MiB-aligned `MADV_HUGEPAGE` allocation to avoid Haswell's small-dTLB thrashing.

### 4. Physical-core-first adaptive spin-barrier pool
- Checking `/sys/devices/system/cpu/cpu*/topology/core_id` revealed `cpu0`/`cpu1` share physical core 0 and `cpu2`/`cpu3` share physical core 1 (pinning 2T to `{0, 1}` dropped bandwidth to 6.22 GB/s!).
- Thread pool pins `tid 0 → cpu0`, `tid 1 → cpu2`, `tid 2 → cpu1`, `tid 3 → cpu3`:
  - **`n=1` TG (2T):** runs on `{cpu0, cpu2}` while **`{cpu1, cpu3}` stay asleep in `pthread_cond_wait`** (no idle spinning stealing cycles). Total barrier spin-wait across all 24 layers + LM head dropped to **2.49 ms (2.4% of TG)**.
  - **`n >= 2` prefill & `spec4` (4T):** wakes all 4 logical threads to saturate AVX2 FMA throughput.

### 5. `q4_8row` micro-interleaved layout + unsigned-nibble `vpmaddubs_epi16`
- **Unsigned-nibble trick:** `Q4_0` nibbles are already unsigned `[0..15]`, so $\sum (w_i - 8) x_i = \sum w_i x_i - 8 \sum x_i$ feeds directly into `_mm256_maddubs_epi16(w_u8, x_s8)` with precomputed `-8 * sigma` — eliminating `sub_epi8`, `abs_epi8`, and `sign_epi8` from the hot loop.
- **`q4_4row` → `q4_8row`:** Our first `q4_4row` batch kernel spilled 32 YMM accumulators on Haswell's 16-YMM register file (`pp128 = 17.4 tok/s`). Switching to `q4_8row` (8 rows × 4 cols micro-interleaved, 144 B/block) packs 8 output rows into **1 YMM register** (zero horizontal sums; an `8×4` tile uses only 4 YMM accumulators), doubling **`pp128` (`17.4 → 34.6 tok/s`)** and **`spec4` (`14.9 → 27.5 tok/s`)**, and lifting dense `tg32` to **10.82 tok/s**.

### 6. Dynamic SwiGLU FFN skipping (`ffn_up` + block-major `ffn_down`)
After fixing the LM head, FFN accounted for **63.5% of TG (65.7 ms, 637 MiB @ 9.70 GB/s — 100% RAM-saturated)**. To beat the 9.7 GB/s wall on `n=1` TG without lower-bit re-quantization, we skip near-zero SwiGLU neurons dynamically:

- **`ffn_up` sparsity sweep** (`|silu(gate[i])| < thr`, greedy `"What is 17 * 23?"`):
  | `thr` | Neurons skipped | Output quality |
  | ---: | ---: | --- |
  | `0.00` | `0.0%` | Baseline exact (`391`) |
  | `0.05` | `25.9%` | Nearly identical token-for-token (`391`) |
  | **`0.08`–`0.10`** | **`~40–49.9%`** | **Clean reasoning & exact `391` (sweet spot)** |
  | `0.15` | `67.7%` | Correct (`391`), slightly repetitive |
  | `0.20+` | `82.9%+` | Arithmetic errors / collapse |
  Active `ffn_up` rows are read directly from the mmap'd 1-row `gguf_q4_0` tensor (0 extra RAM), skipping 1,152 B per inactive neuron.

- **`ffn_down` block-major skipping sweep** (`X[b].d * 127 < down_thr`, 32-neuron `Q8_0` blocks):
  | `down_thr` | 32-neuron blocks skipped | Output quality |
  | ---: | ---: | --- |
  | `0.00` | `0.0%` | Baseline exact (`391`) |
  | **`0.07`–`0.08`** | **`~38–44.6%`** | **Clean reasoning & exact `391` (sweet spot)** |
  | `0.12+` | `66.3%+` | Starts looping |
  Repacking `ffn_down` in **block-major `[nb][M/8]`** layout turns each 32-neuron K-block into a contiguous **36 KiB** chunk (18 KiB/thread), so inactive blocks are skipped cleanly from RAM while each thread's 4 KiB output accumulator stays resident in L1d cache.

### 7. N-gram speculative decoding (`k=4`)
- Looks up matching 2..5-grams in conversation history (zero extra RAM/model), saves the 13 short-conv states (624 KiB), verifies up to 4 tokens in one 4T `q4_8row` batch pass, and rolls back conv/KV state to the exact last accepted token.

### 8. Rejected experiments (ruled out by microbenchmarks)
- **Q4_0 nibble entropy coding (Huffman/rANS):** Measured `3.767 bits/nibble` on `blk.0.ffn_gate.weight` (only 5.8% theoretical compression vs 4.000 raw — not worth the decode overhead).
- **Fused sparse `ffn_up + ffn_down` FP32 AXPY:** Measured `3.08 ms/layer` at 50% active vs `~1.83 ms/layer` dense — dequantizing `Q4_0` to FP32 for an outer-product AXPY took ~5× more ALU ops than `vpmaddubs_epi16`.
- **Offline neuron frequency permutation for `ffn_down`:** Measured `never_fired = 0.0%`, `rare(<10%) = 1.7%` across 64 tokens → static frequency sorting yielded only `0.4%` exact all-zero 32-neuron blocks, whereas dynamic `max_abs` block skipping hit `44.6%` with zero permutation.

---

## Benchmark Progression (`LFM3-1.7B-QAD-Q4_0`, `performance` mode)

| Stage | `pp128` (4T) | `tg32` (2T) | `spec4` (4T, k=4) | Notes |
| --- | ---: | ---: | ---: | --- |
| `xellm` baseline (`-t 2`) | 32.48 tok/s | 4.04–4.55 tok/s | — | 61% of TG in raw `Q6_K` LM head |
| `lfm3.c` v1 (`q4_4row`, unpinned) | 17.87 tok/s | 5.29 tok/s | 13.51 tok/s | Idle HT threads spinning |
| `lfm3.c` v2 (`q4_4row`, pinned `{0,2}`, unsigned `maddubs`) | 17.40 tok/s | 8.13–9.66 tok/s | 14.92 tok/s | 2.4% barrier wait; ~9.4 GB/s eff |
| `lfm3.c` v3 (`q4_8row`, dense `--sparse 0 --down-thr 0`) | 24.5–34.5 tok/s | 8.91–10.82 tok/s | 20.2–25.1 tok/s | Zero-spill `8×4` batch GEMM |
| **`lfm3.c` v4 (`q4_8row` + sparse `up=0.08`, `down=0.07`)** | **30.71–34.59 tok/s** | **11.34 tok/s** (`88.2 ms`) | **24.60–27.52 tok/s** | **End-to-end greedy chat: 10.86 tok/s** (`spec: 20/54`) |

---

## Per-Layer Architecture & Timing Breakdown (Dense Profile, `9.66 tok/s`)

Measured averaged over 16 TG tokens (`n=1`, 2T pinned `{cpu0, cpu2}`, depth 128, before `ffn_up`/`ffn_down` skipping):

```text
  token_id ─► token_embd (Q6_K, 1 row)                                 0.005 ms
     │
     ▼   24 Layers (E=2048, FF=7680, H=16, KV=4, D=128, K=7)
     │   13× CONV (L0,1,3,5,7,9,11,13,15,17,19,21,23): avg 3.80 ms/layer -> 49.35 ms (47.7%)
     │    6× GLOB (L2,6,10,14,18,22):                  avg 3.61 ms/layer -> 21.63 ms (20.9%)
     │    5× SWA  (L4,8,12,16,20, window=256):         avg 3.39 ms/layer -> 16.95 ms (16.4%)
     │     ├─ FFN (gate + up + SiLU + down, 637 MiB):                       65.69 ms (63.5%)
     │     ├─ Conv mixers (13 layers):                                      12.86 ms (12.4%)
     │     ├─ Attn mixers (11 layers):                                       9.09 ms ( 8.8%)
     │     └─ Norms + PostNorms:                                             0.31 ms ( 0.3%)
     ▼
  Coarse-to-Fine LM Head (128,000 × 2,048)                                  15.37 ms (14.8%)
     ├─ Stage 1: Q4_0 coarse screen (128k rows, 140.6 MiB)                  14.55 ms
     └─ Stage 2: Exact Q6_K re-score (top-128 rows, 215 KiB)                 0.82 ms
     │
     ▼
  TOTAL TG (dense, 2T): 103.52 ms (9.66 tok/s) | total spin-barrier wait: 2.49 ms (2.4%)
  With sparse ffn_up (0.08) + block-major ffn_down (0.07): 88.2 ms/tok (11.34 tok/s)
```
