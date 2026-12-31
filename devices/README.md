# Device-Specialized Engines

Standalone, single-file or minimal-dependency inference engines tuned for specific legacy or constrained hardware where `xellm`'s main Intel Level Zero (Gen 12+ / Arc) path does not apply.

## Devices

### [ThinkPad T440 (`thinkpad-t440/`)](thinkpad-t440/README.md)
Single-file C engine ([`lfm3.c`](thinkpad-t440/lfm3.c)) specialized for **LFM3-1.7B (`QAD-Q4_0`)** on a 2013 Lenovo ThinkPad T440 (**Intel Core i5-4300U** Haswell 2c/4t AVX2, **7.6 GiB single-channel DDR3L** @ ~9.1 GB/s, Haswell HD 4400 iGPU without Level Zero). Combines a 2 MiB-aligned `MADV_HUGEPAGE` weight arena, physical-core-first spin-barrier threading, `q4_8row` unsigned-nibble AVX2 kernels, a coarse-to-fine `Q4_0` + exact `Q6_K` LM head (~9.8× faster than raw `Q6_K`), dynamic SwiGLU `ffn_up`/`ffn_down` skipping, and `k=4` n-gram speculative decoding — lifting token generation from **4.0–4.5 tok/s** (`xellm` baseline) to **10.8–11.4 tok/s** (and up to **24–27 tok/s** on accepted speculative bursts).
