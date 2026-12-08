# BTT (Better Than Transformer) — Architecture & Benchmark Plan

Copyright (c) 2026 Talmeez Ahmad

## Goal
Build a genuinely better Transformer architecture and optimizer from scratch in PyTorch engineered specifically to thrive on an **8 GB GPU** (`gpupc`, NVIDIA GeForce RTX 4060 Ti, 7.4 GB usable VRAM) — keeping real token-by-token attention and full context intact while attacking every memory and compute bottleneck of a stock Transformer + stock AdamW stack.

---

## 1. BTT v1 Architecture

Every piece directly offsets the trade-off of the previous piece:

1. **2-to-1 Blended-KV Attention (`T × (T/2)`)**
   - Keeps real token-by-token attention (`T` full-resolution queries) and 100% of the context.
   - Completed adjacent pairs of past tokens `(0,1), (2,3), ...` are fused into a single Key/Value memory slot via a lightweight learned pair-blending projection (`2*d_kv -> d_kv` with a learned gate, not naive averaging).
   - **Strict causality (zero future leakage):** Query at position `t` attends only to completed past pairs `j` where `2*j + 1 < t`, plus a sharp local self-token attention/residual branch for the current uncompleted token `t` (and `t-1` when `t` is odd).
   - **Payoff:** Cuts attention compute and KV-cache memory in half (`T × (T/2)`).

2. **Looped Transformer Core + FlashAttention / SDPA**
   - Instead of spending 8 GB of VRAM on 16–24 separate layer weights, BTT invests its parameter budget into a tighter, richer core stack of `L_unique` layers (e.g., 4–6 layers) and **loops hidden states through the core `K` times** (e.g., `K = 3` or `4`) with learned per-loop step embeddings / adaptive gating.
   - Uses PyTorch's fused `F.scaled_dot_product_attention` (FlashAttention / Memory-Efficient SDPA on RTX 4060 Ti BF16 Tensor Cores) so attention runs fast without materializing `O(T²)` memory.
   - **Payoff:** 3×–4× effective reasoning depth for **zero extra unique weight VRAM**.

3. **Shared, In-Place Refined KV Cache Across Loops**
   - A naive looped transformer allocates a separate KV cache per loop (`K×` bloat), which would destroy the 2-to-1 savings.
   - BTT maintains **one shared KV cache per unique layer** (`L_unique × (T/2)` slots total — **8× smaller** than a `4*L_unique`-layer stock Transformer!).
   - During **training/prefill**, Loop 1 computes the initial blended KV slots and subsequent loops refine them in-place via a lightweight gated residual update (`kv = kv + gate * delta_kv`).
   - During **generation**, already-completed past blended pairs are **reused across all loops** without recomputation; only the newly generated token refines across loops, and once a pair completes, its post-loop refined pair is blended and committed into the shared KV cache.

4. **Loop-1 Draft Head with Auxiliary Loss (Self-Speculative Decoding)**
   - Looping increases inference compute per token; BTT wins that speed back without loading a second model in VRAM.
   - After **Loop 1**, a lightweight **Draft Head** predicts next-token logits and is trained jointly with an **auxiliary loss** (next-token cross-entropy + KL-divergence distillation toward the final loop's output distribution).
   - At inference time, **Loop 1** drafts `γ` tokens ahead (e.g., 3–4 tokens) at 1-loop speed, and the **full multi-loop pass** verifies all `γ` drafted tokens **in parallel in a single forward pass**, accepting matching prefixes losslessly.

---

## 2. BTT-Adam (Forked, 8-GB-Optimized AdamW)

Stock FP32 AdamW consumes **16 bytes/parameter** (BF16 weights + FP32 master weights + BF16 grads + FP32 `m` + FP32 `v`). **BTT-Adam** is a drop-in PyTorch optimizer forked from AdamW that slashes memory to **~4.5–5 bytes/parameter** while improving looped-transformer convergence:

1. **Factored Second Moment (2D Matrices):** Instead of storing a full FP32 variance tensor `v` (4 bytes/param), store row-wise and column-wise exponential moving averages (`v_row`, `v_col`, ~0.01 bytes/param) and reconstruct per-element variance on the fly (Adafactor/Adam-mini style). 1D parameters (norms/biases) keep exact FP32 `v` since they are tiny.
2. **Block-Quantized INT8 Momentum (`m`):** Store first-moment `m` in per-block scaled `int8` (1 byte/param + negligible FP16 block scales) instead of 4-byte FP32.
3. **BF16 Native Weights + Stochastic Rounding:** Eliminate the 4-byte FP32 master weight copy by updating BF16 parameters directly with **unbiased stochastic rounding**, preserving small learning-rate updates without precision collapse.
4. **Cautious Weight Updates:** Mask updates where the momentum direction disagrees with the current gradient sign (`mask = (m * g > 0)`), rescaled by mask density — proven free convergence win with zero extra memory.

---

## 3. Verification & 3-Way Benchmark Plan (`gpupc`, RTX 4060 Ti 8 GB)

Before any full run, run automated unit tests verifying:
- **Zero future leakage** (perturbing token `t+1` produces exact `0.0` diff in outputs at `<= t`).
- **Shared KV cache equivalence** (prefill + incremental decode matches full-sequence forward pass).
- **Self-speculative draft verification** (speculative decoding output matches greedy full-loop decoding token-for-token, and measures acceptance rate & `tok/s` speedup).
- **BTT-Adam memory & convergence** (verified VRAM drop vs stock AdamW + convergence on synthetic & real LM tasks).

### 3-Way Head-to-Head Showdown (Exact Same Dataset & Unique Parameter Budget)
1. **Stock Transformer + Stock AdamW** (baseline: standard causal SDPA, unlooped, same unique param count)
2. **BTT v1 + Stock AdamW** (isolates the architectural win: loss, KV VRAM, draft speedup)
3. **BTT v1 + BTT-Adam** (proves the full stack: loss, peak training VRAM, KV VRAM, and generation `tok/s`)

---

## 4. Next Iteration Roadmap (v4 — Multi-Billion Low-VRAM, 100% GPU-Resident)

**Hard Systems Rule — Zero PCIe Offloading, Zero CPU Host Syncs:**
- Everything (weights, active KV cache, gradients, and `BTT-Adam` optimizer state) stays **100% resident in GPU VRAM** on the 8 GB RTX 4060 Ti.
- Never shuffle experts, weights, or optimizer states over PCIe between CPU RAM and GPU VRAM (explicitly avoiding the `~1.0K tok/s` PCIe/host-sync bottleneck experienced in Cosmic's 4B MoE).

**How v4 Scales Past `1.2B unique / 3.5B effective` to `2B+ unique / 6B+ effective` Inside 8 GB VRAM (Still 100% a Real Transformer):**
1. **128-Token Chunked LM-Head Cross-Entropy:** Eliminates the `(B, T, vocab_size)` logit VRAM spike at large vocabularies and long contexts.
2. **INT4 Quantized `BTT-Adam` Momentum (`0.5 B/param`):** Shrinks optimizer state from `~1.01 B/param` down to `~0.52 B/param` (~15× smaller than Stock FP32 AdamW).
3. **Quantized-Weight Linear Layers (INT8 / 4-bit weights with BF16 Tensor Core compute):** Cuts weight VRAM by 2×–4× while staying 100% GPU-resident.
4. **Optional GPU-Resident Sparse MoE Only:** Only add Sparse MoE if **all** experts stay inside GPU VRAM and execute via fused grouped GEMMs with zero CPU synchronization.

