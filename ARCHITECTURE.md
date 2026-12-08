# Universe-LM (Internal Codename: BTT) — Plain-English Architecture Guide

Copyright (c) 2026 Talmeez Ahmad

> **Core Thesis:** **Universe-LM** exists to prove that Transformers can scale up in intelligence **without** blindly throwing more raw parameters at the problem. You don't need 10B separate weights in VRAM to get 10B-class reasoning depth — you need smarter attention, recycled depth with a shared memory, self-speculative speed recovery, and an optimizer that respects an 8 GB GPU.

This document explains **every single piece** of **Universe-LM** (`BTT v2.1+`) and **BTT-Adam** in plain English, keeping the real technical names while translating what every piece physically does in memory and compute on an **8 GB GPU** (RTX 4060 Ti).

---

## 1. The Core Philosophy

Standard Transformers waste an absurd amount of VRAM and compute on an 8 GB card in four places:
1. **Attention length (`T × T`):** Every new token re-reads every single old token one by one, forever.
2. **Attention width (`d_attn = d_model`):** Attention layers use huge weight matrices even though attention mostly does *routing*, while the MLP holds most of the *knowledge*.
3. **Depth (`L` separate layers):** Getting 18–24 layers of reasoning depth normally requires storing 18–24 separate copies of layer weights and 18–24 separate KV caches.
4. **Stock FP32 AdamW:** Burns **16 bytes per parameter** (FP32 master weights + FP32 momentum + FP32 variance + BF16 weights/grads) before you even fit a single batch of text.

**BTT v2 + BTT-Adam** keeps **real token-by-token attention** and **full context**, and systematically attacks all four bottlenecks at once.

---

## 2. BTT v2 Architecture (`btt/model.py`)

### A. 2× Compressed Attention Layers (with Full RoPE Positions)
- **What it is:** Inside every attention block, the `Q`, `K`, `V`, and `O` projections run at **half the model width** (`d_attn = d_model // 2`, e.g., `192` instead of `384`). The main residual stream and the SwiGLU MLP stay at **full width** (`384`, and we reinvest saved parameters into a wider MLP `d_ff = 1152`).
- **How it keeps full positions:** Even though each head is narrower (`head_dim = 32`), we still apply exact, full-resolution **RoPE (Rotary Position Embeddings)** to every single token at its exact position (`0, 1, 2, …, T-1`). Nothing about token order is blurred or lost.
- **Physical payoff:** Cuts attention weights, attention compute, training activations, *and* KV-cache width in half — while giving the MLP more room to store actual knowledge.

### B. Hybrid Crisp Local Window (`W = 16`) + 2-to-1 Blended Long-Range Memory
- **Crisp Local Window (last 16 tokens):** The most recent 16 tokens stay **100% raw and unblended**. Every token attends directly to its immediate neighbors so spelling, punctuation, code syntax, and local grammar stay razor-sharp.
- **2-to-1 Blended Long-Range KV (everything older than 16 tokens):** Once tokens age past the 16-token window, adjacent pairs `(0, 1)`, `(2, 3)`, `(4, 5)` are fused into **one single Key/Value memory slot** by a tiny **learned gated pair-blender**:
  - Not dumb averaging! A tiny neural gate looks at both tokens in the pair and learns *how much* of each token to keep (`gate * even + (1 - gate) * odd`) so important words survive and filler shrinks.
- **Learned Attention Sink (slot 0):** A single learned anchor slot sits at the front of the global KV memory so early tokens (positions `0..15`, before any older pairs exist) always have a stable softmax target instead of dividing by zero.
- **Strict Causality (Zero Cheating):**
  - The local window only sees `[t - 16 .. t]`.
  - The global blended attention only sees completed pairs strictly older than the local window (`2*j + 1 <= t - 16`).
  - No token can ever peek at a future token — verified to exact `0.0` difference in `tests/test_btt.py`.
- **Physical payoff:** Cuts long-range attention compute and KV-cache length in half (`T × (T/2)`) without dropping a single token from the context.

### C. Looped Transformer Core + Shared, In-Place Refined KV Cache
- **Looped Depth:** Instead of storing 18 separate layers in VRAM, BTT v2 stores **6 unique layers** and loops hidden states through them **3 times** (`6 × 3 = 18 effective layers`).
  - Each loop adds a small learned **loop step embedding** (so the layers know whether they're on Loop 1, Loop 2, or Loop 3) and a gentle **input anchor** back to the original token embedding so representations don't drift.
- **Shared KV Cache Across Loops (No Naive `K×` Bloat):**
  - A naive looped transformer stores a separate KV cache for every loop (`3×` or `4×` bloat), which would wipe out our compression wins.
  - BTT v2 keeps **ONE shared KV cache per unique layer** (`6` caches total, not `18`!):
    - **During training/prefill:** Loop 1 computes the initial blended KV pairs; Loops 2 and 3 refine them **in-place** using a small learned gate (`kv = kv + gate * delta`).
    - **During generation:** Already-committed past blended pairs are **reused across all 3 loops** with zero recomputation. Only the newly generated token refines across Loops 1 → 2 → 3 before being committed to the shared cache.
- **Per-Loop Gradient Checkpointing:** During training, PyTorch doesn't keep all 3 loops' intermediate activations in VRAM at once — it recomputes each loop's activations during backprop, slashing peak training VRAM by **~3×** (actually **lower** than an unlooped Stock Transformer!).
- **Combined KV-Cache Win:** `2×` (2-to-1 pair blend) × `2×` (2× compressed attention width) × `3×` (shared across 3 loops) = **~3.94× smaller** than a 6-layer Stock Transformer, and **~11.8× smaller** than an 18-layer Stock Transformer of the same depth!

### D. Loop-1 Draft Head + Auxiliary Loss (Self-Speculative Decoding)
- **The problem looping creates:** Running 3 loops per token costs ~3× more compute during token-by-token generation.
- **The BTT fix (no second model needed):** Right after **Loop 1**, a tiny **Draft Head** (one lightweight residual linear adapter + RMSNorm, sharing the main `lm_head` weights so it costs almost zero VRAM) predicts the next token.
- **Auxiliary Training Loss:** During training, the Draft Head gets trained with two light losses:
  - `0.10 × CrossEntropy` (predict the real next token), plus
  - `0.08 × KL-Divergence` (match the final Loop-3 probability distribution).
  - Keeping these weights light (`0.10` and `0.08`) is crucial: Loop 1 becomes a great fast guesser (~73–76% match with Loop 3) *without* stopping Loops 2 and 3 from thinking deeper.
- **At Inference Time:** Loop 1 rapidly drafts `γ = 4` tokens ahead at 1-loop speed, and then **one parallel Loop-3 pass** verifies all 4 drafted tokens at once — accepting every matching prefix losslessly and giving a **~1.4× speedup** with zero extra model in VRAM.

---

## 3. BTT-Adam Explained in Plain English (`btt/optim.py`)

Stock PyTorch **FP32 AdamW** needs **16 bytes per parameter** to train a model:
- `2 bytes` for BF16 weights + `2 bytes` for BF16 gradients
- `4 bytes` for a hidden FP32 "master copy" of the weights
- `4 bytes` for `m` (momentum: the running average of which direction each weight wants to move)
- `4 bytes` for `v` (variance: the running average of how noisy/large each weight's gradients are, used to scale step sizes)

**BTT-Adam** is a forked, drop-in upgrade to AdamW that cuts optimizer + weight memory by **4×** (and optimizer state alone by **~7.8×**) while actually converging **better** than stock AdamW. Here is every trick inside it in plain English:

### 1. Factored Second Moment (`v_row` and `v_col` instead of a full `v` matrix)
- **Stock AdamW:** For a `384 × 1152` weight matrix (`442,368` weights), it stores a separate FP32 variance number for every single weight (`1.77 MB`).
- **BTT-Adam:** Instead of storing a whole grid of `384 × 1152` variance numbers, it stores just **one average variance per row** (`384` numbers) and **one average variance per column** (`1,152` numbers) — only **`6 KB` instead of `1.77 MB` (~300× smaller!)**.
- When updating weights, it multiplies `v_row × v_col` (normalized by the mean) on the fly to reconstruct each weight's adaptive step scaling. *(Tiny 1D parameters like RMSNorm weights keep exact FP32 `v` since they cost almost nothing.)*

### 2. Per-Block INT8 Quantized Momentum (`m_q` + `m_scale`)
- **Stock AdamW:** Stores momentum `m` in 32-bit floats (`4 bytes/param`).
- **BTT-Adam:** Chunks `m` into small blocks of `256` numbers, finds the max absolute value of each block (`m_scale`, stored in FP16), and compresses the `256` momentum values into 8-bit integers (`-127` to `+127`, `1 byte/param`).
- On each step: dequantize → apply momentum update → re-quantize. Cuts momentum VRAM by **4×** with virtually zero accuracy loss.

### 3. Native BF16 Weights + Stochastic Rounding (Kills the FP32 Master Copy)
- **Why stock AdamW keeps a 4-byte FP32 master copy:** BF16 only has 7 bits of precision. If a weight is `1.0` and the optimizer wants to nudge it by `+0.0002`, standard rounding rounds `1.0002` straight back down to `1.0` — so the model stops learning!
- **How BTT-Adam kills the FP32 copy:** It computes the updated weight temporarily in FP32, then applies **unbiased stochastic rounding** back to BF16:
  - Think of it like flipping a weighted coin! If a number sits 20% of the way between two BF16 values, stochastic rounding rounds it UP 20% of the time and DOWN 80% of the time.
  - Over many steps, the tiny updates accumulate **exact on average** with **zero FP32 master weights** sitting in VRAM!

### 4. Cautious Weight Updates (`mask = (m * g > 0)`)
- **What it does:** Before applying a step to each weight, BTT-Adam checks: *"Does my long-term momentum `m` agree in sign with today's gradient `g`?"*
  - If **yes** (`m * g > 0`): take the step!
  - If **no** (momentum and today's gradient are fighting each other): **skip that weight's update this step** (`0`), and gently rescale the agreeing weights (clamped so we never amplify more than `4×`, i.e., `density >= 0.25`).
- **Physical payoff:** Zero extra memory, dramatically cleaner updates on looped transformers, and a massive drop in validation loss (`1.6055 → 1.5555` over Stock AdamW!).

---

## 4. Verified Head-to-Head Scorecard (`gpupc`, RTX 4060 Ti 8 GB)

TinyShakespeare Byte-Level, 400 steps, `T = 512`, matched ~9.6–9.8M unique parameters:

| Model + Optimizer | Unique / Effective Params | Eff. Layers | Val Loss | Val PPL | Peak Train VRAM | Weight + Opt VRAM | KV Cache (`T=1024`) | Decode `tok/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock Transformer + Stock AdamW** | `9.84M unique / 9.84M effective` | 6 | 1.6514 | 5.21 | 702.1 MB | 112.5 MB | 4,608 KB | 212.0 |
| **Universe-LM (BTT v2) + Stock AdamW** | `9.57M unique / ~28.7M effective` | 18 | 1.6055 | 4.98 | 843.6 MB | 109.5 MB | **1,170 KB (3.94× smaller)** | 37.1 std / **52.9 spec** |
| **Universe-LM (BTT v2) + BTT-Adam (BF16)** | `9.57M unique / ~28.7M effective` | 18 | **1.5555** | **4.74** | **640.5 MB** | **27.7 MB (4.06× smaller)** | **1,170 KB (3.94× smaller)** | 37.7 std / **96.5 spec (v2.1 fast-decode!)** |

*Fast-decode v2.1 (`bench_decode.py`, static pre-allocated KV + fused `wqkv`/`SwiGLU`):* **`96.5 tok/s`** lossless self-speculative decode — **+21.4% faster than a same-depth 18-layer Stock Transformer (`79.5 tok/s`)**, with **11.8× smaller batched KV cache** (`19.4 MB` vs `229.5 MB` at `B=16, T=1024`).

---

## 5. Universe-LM v4 Upgrades (100% GPU-Resident Multi-Billion Scaling)

- **Option B Anti-Contamination 2-Chunk KV Cache (`Base KV` + `Deep KV`):** Loop 0 writes `Base KV` once and never touches it again; Loops 1..K-1 write only to `Deep KV` and attend to a learned gated blend `(1 - g) * Base + g * Deep`. Verified **`2.38e-07` exact train-vs-decode parity** (zero KV contamination!), still **`1.97×` smaller** than 6L Stock and **`7.88×` smaller** than 16L same-depth Stock — AND dropped validation loss to a new record **`1.5426` (`4.68 PPL`)**!
- **128-Token Chunked LM-Head Cross-Entropy:** Eliminates `(B, T, V)` logit VRAM spikes during training.
- **BTT-Adam v2 Packed INT4 Momentum (`~0.52 B/param`):** Packs momentum into 4-bit signed integers (2 values/byte) → **`15.3×` smaller optimizer state** than Stock FP32 AdamW (`4.9 MB` vs `75.0 MB` at 9.6M params).
- **100% GPU-Resident `Int8Linear` Weights (`btt/quant.py`, Zero PCIe Offloading):** Stores heavy 2D weights directly in GPU VRAM as per-row `int8` (`1 B/param`), dequantizing on-the-fly on BF16 Tensor Cores and updating directly with stochastic rounding. Cuts Weight+Opt VRAM by **`7.87×`** (`14.3 MB` vs `112.5 MB`) while still beating Stock Transformer on val loss (`1.5508` vs `1.6424`), and scales 100% GPU-resident on ONE 8 GB RTX 4060 Ti to **`1.84B unique / 5.48B effective` (`6,583 MB`)** and **`2.23B unique / 6.64B effective` (`7,905 MB`)** — **5.2× more unique / 15.5× more effective than Stock Transformer + Stock AdamW!**

