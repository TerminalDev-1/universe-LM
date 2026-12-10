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

---

## 6. Universe-LM v5: Compressed Latent `Attention` + Native Integrated Drafting + Adaptive Looping (`btt/attention.py`)

Universe-LM v5 removes v4's `T/2` pair-blending, half-width attention (`d_model // 2`), and separate `draft_adapter` side-branch, replacing them with three clean upgrades that keep **100% full `T × T` token-by-token attention** while being **faster and leaner** on an 8 GB GPU:

### A. Compressed Latent `Attention` (Full `T × T` Multi-Head Latent Attention)
- **Full `T × T` Resolution & Full Width:** Every token attends directly to every previous token (zero 2-to-1 pair-smearing) at full `d_model` attention width (`n_heads * d_v = d_model`).
- **One Compressed Latent Vector per Token (`c_kv`):** Instead of storing giant separate Key (`K`) and Value (`V`) tensors for every head, each token is projected down into **one compact latent vector `c_kv`** (`d_latent = 64` at `d_model = 384`, stabilized with `RMSNorm`) plus **one tiny shared RoPE position key `k_rope`** (`d_rope = 16`, shared across all heads).
  - Only `c_kv + k_rope` (`80` numbers/token/chunk) sits in the KV cache — **smaller than v4's `T/2` pair-blended cache** (`1,920 KB` vs `2,340 KB` at `T=1024`), **2.40× smaller** than Stock 6L (`4,608 KB`), and **7.20× smaller** than same-depth Stock 18L (`13,824 KB`).
- **Native FlashAttention on Training / Prefill:** Dropping custom `T/2` pair-blending and custom attention masks lets PyTorch run straight through fused **FlashAttention / SDPA**, making v5 train **1.92× faster** than v4 (`58.0s` vs `111.1s`) with **~100 MB lower peak training VRAM** (`583.2 MB` vs `680.7 MB`).
- **Decode-Time Matrix Absorption:** During single-token generation (`T = 1`), we fold the Key decompression matrix (`W_uk`) into the new token's Query (`Q_nope`) *before* attending, so the GPU attends directly against the compact `c_kv` latent cache without ever expanding `K` and `V` back out in VRAM. Verified **`2.24e-08` max diff** vs full SDPA (mathematically identical!).
- **Anti-Contamination 2-Chunk Latent Cache:** Keeps v4's clean `Base Latent` (written once on Loop 0, strictly read-only afterward, verified `3.58e-07` parity) + `Deep Latent` (refined on Loops 1..K-1) split.

### B. Native Integrated Drafting (Zero Separate Draft Head)
- **No `draft_adapter` or `draft_norm`:** Every loop (`Loop 1`, `Loop 2`, `Loop 3`, ...) reads out directly through the **exact same `final_norm` + `lm_head`**.
- **Lossless Self-Speculative Payoff:** Sharing the output head natively boosted speculative acceptance from **`67.6% → 83.1%`** and decode speed from **`58.5 → 97.1 tok/s`** (**+66% faster than v4**).

### C. Adaptive Looping (Learned Per-Token Halting Gate)
- **Learned `halt_gate` (`d_model → 1`):** At the end of each loop, a tiny linear gate predicts whether the current token is "done thinking" or needs another loop.
- **Differentiable Ponder Training:** Trained with a clean `0.85 × final_loop_CE + 0.15 × ponder_weighted_CE` loss (computed in 128-token chunks for flat VRAM) plus a gentle target-loop prior (`target_loops = 2.0`), so easy tokens learn to halt on Loop 1 while hard tokens push probability mass to Loops 2–3.
- **Adaptive Early-Exit Decode (`generate_adaptive()`):** Easy tokens exit immediately after Loop 1 (mirroring their `Base Latent` into their `Deep Latent` slot so future deep loops stay clean), while hard tokens loop deeper automatically — hitting **`89.8 tok/s`** at **`1.67` average loops** (`[75, 19, 33]` tokens exiting at Loops 1, 2, 3).

### D. Verified v5 Head-to-Head Scorecard (`gpupc`, TinyShakespeare, 400 steps, `T = 512`)

| Model + Optimizer | Unique / Effective Params | Val Loss (PPL) | Train Time | Peak VRAM | Weight + Opt | KV Cache (`T=1024`) | Decode `tok/s` |
|---|---|---:|---:|---:|---:|---:|---|
| **Stock Transformer (6L) + AdamW** | `9.84M` / `9.84M` | `1.6426` (`5.17`) | `11.0s` | `687.3 MB` | `112.6 MB` | `4,608 KB` | `209.8` std |
| **Universe-LM v4 (`T/2` Pair-Blend) + BTT-Adam v2** | `9.57M` / `28.21M` | **`1.5426`** (`4.68`) | `111.1s` | `680.7 MB` | `23.2 MB` | `2,340 KB` (`T/2`) | `48.4` std / `58.5` spec (`67.6%`) |
| **Universe-LM v5 (`Attention`, `d_latent=64, d_rope=16`, 400 steps) + BTT-Adam v2** | `9.84M` / `29.31M` | `1.5966` (`4.94`) | **`58.0s`** | **`583.2 MB`** | `23.8 MB` | **`1,920 KB` (Full `T × T`)** | **`50.5` std / `97.1` spec (`83.1%`) / `89.8` adaptive (`1.67L`)** |
| **Universe-LM v5 (`Attention`, equal wall-clock time, 760 steps) + BTT-Adam v2** | `9.84M` / `29.31M` | **`1.4425`** (**`4.23`**) | **`109.6s`** | **`583.2 MB`** | `23.8 MB` | **`1,920 KB` (Full `T × T`)** | **`50.5` std / `84.2` spec (`68.8%`) / `75.9` adaptive (`1.96L`, `[63,6,58]`)** |
| **Universe-LM v5 Ablation (`d_latent=96, d_rope=32`, 400 steps) + BTT-Adam v2** | `9.86M` / `29.37M` | `1.5990` (`4.95`) | `61.0s` | `602.6 MB` | `23.9 MB` | `3,072 KB` (Full `T × T`) | `50.6` std / `63.6` spec (`46.1%`) / `87.3` adaptive (`1.72L`) |

*Ablation & Bottleneck Takeaway:* We systematically ruled out ponder-loss weight (`0.50 → 0.15`), latent width (`64 → 96`), and `w_uk`/`w_uv` init scaling (`0.02 → 0.049`, which hurt to `1.6274`). The remaining `0.05` gap at 400 steps on byte-level text is the standard early-step co-adaptation overhead of two-stage low-rank latent projections (`wkv_a → w_uk/w_uv`) vs single-matrix `wqkv` (plus v4's wider `d_ff=1152` MLP and `W=16` local character bias) — while v5 trains **1.92× faster per step** (`58.0s` vs `111.1s`), so in equal wall-clock time v5 processes nearly **2× more tokens** and drops val loss to **`1.4425` (`4.23` PPL)**.

### E. Verified v5 8 GB RTX 4060 Ti Scaling Ceiling (`probe_v5_ceiling.py`, Zero PCIe / WDDM Spillover)
With **Per-Layer Gradient Checkpointing** (`btt/attention.py`) + **Per-Row INT8 Quantized Gradients** (`1.0 B/param` instead of `2.0 B/param` BF16 in `btt/quant.py` + `btt/optim.py`), total training memory drops to **`~2.5 B/param`** (`1.0` weight + `0.5` INT4 opt + `1.0` INT8 grad) with **100% full `T × T` Attention untouched**:
- **Zero-Spillover Pure-VRAM Ceiling (`seq_len = 256, bs = 1`):**
  - `BF16 + INT4-m`: **`1.29B unique / 3.84B effective`** (`2048d 28L×3`) in **`6,415 MB`** at **`2.09s/step`**.
  - `INT8 + INT4-m + INT8-grad`: **`2.58B unique / 7.71B effective` (3L) / `10.27B effective` (4L)** (`2560d 36L×3`) in **`6,289 MB`** at **`7.93s/step`** (**6.0× more unique / 18.0× more effective** than Stock Transformer + AdamW's `427.9M` ceiling on ONE 8 GB GPU — zero WDDM spillover!).
- **Zero-Spillover Pure-VRAM Full `seq_len = 1024, bs = 1` Training (`INT8 + INT4-m + INT8-grad`):**
  - **`927.8M unique / 2.75B eff` (3L) / `3.66B eff` (4L):** **`2,817 MB`** peak VRAM (`3.41s/step`, `22.5 MB` KV).
  - **`1.38B unique / 4.12B eff` (3L) / `5.48B eff` (4L):** **`3,783 MB`** peak VRAM (`5.06s/step`, `33.8 MB` KV).
  - **`1.90B unique / 5.67B eff` (3L) / `7.56B eff` (4L):** **`5,240 MB`** peak VRAM (`6.93s/step`, `38.5 MB` KV).
  - **`2.30B unique / 6.85B eff` (3L) / `9.13B eff` (4L):** **`6,101 MB`** peak VRAM (`8.36s/step`, `44.0 MB` KV) — **all 100% pure GPU VRAM, zero WDDM spillover!**
- **Zero-Spillover Pure-VRAM Sparse SwiGLU MoE (`8E/Top-2`, `INT8-W + INT4-M + Fast BF16/INT4-Grad`, Single-Sort Dispatch, Zero Pinned RAM, Full `seq_len = 1024`):**
  - **`1.05B unique` (`315M` active) / `3.13B eff` (3L) / `4.17B eff` (4L):** **`1,905 tok/s`** at `bs=4×4` (`4,716 MB` peak VRAM) and **`1,976 tok/s`** at `bs=8×2` (`5,959 MB` peak VRAM) with `grad_bits=16` (`BF16-grad`).
  - **`1.93B unique` (`571.5M` active) / `5.77B eff` (3L) / `7.69B eff` (4L):** **`3,381 MB`** peak VRAM (`21.0 MB` KV).
  - **`2.96B unique` (`881M` active) / `8.84B eff` (3L) / `11.79B eff` (4L):** **`540 tok/s`** at `bs=2×4` (`6,495 MB` peak VRAM, **5.5× faster** after single-sort MoE dispatch + zero-RNG BF16-scale INT4 grads + `grad_accum`).
  - **`3.49B unique` (`1.04B` active) / `10.44B eff` (3L) / `13.92B eff` (4L):** **`5,842 MB`** peak VRAM (`29.2 MB` KV).
  - **`3.76B unique` (`1.12B` active) / `11.24B eff` (3L) / `14.99B eff` (4L):** **`6,247 MB`** peak VRAM (`31.5 MB` KV) — **8.8× more unique / 26.3×–35.0× more effective than Stock Transformer + AdamW on ONE 8 GB GPU, 100% pure GPU VRAM with zero pinned RAM and zero PCIe offloading!**

### F. Verified Live Training & Browser Render (`VoidOSS/Universe-LM-v5-1B-MoE`)
- **Model:** `1.05B unique` (`315.4M` active/token) / `3.13B effective` (3 loops) / `4.17B effective` (4 loops) (`1536d, 13L×3, 8E/Top-2`, full `T × T` compressed latent `Attention` + Adaptive Looping, `train_universe_v5.py`).
- **45-Minute Initial + 15-Minute Resume (`3.71M` tokens, `step=906`):** `best_loss = 0.195`, `4,530 MB` peak VRAM, `~1,332–1,394 tok/s`. Generated a **100% complete, zero-hand-edited** Three.js 3D WebGL scene (`closed_html=True`, zero console errors, verified live in browser at `demos/v5_1b_moe_render.png`) at **`21.7 tok/s` adaptive** (`1.69` avg loops vs `2.91` avg loops on math), and `20/20` valid Python `edit_file` syntax.
- **245-Minute Cumulative (+30m `max_seq_len=2048` Realistic Black Hole + 6 GLSL Shaders + Arrow-Key 3D Tornado Chaser GameDev Resume, `20.09M` tokens, `step=4,025`):** `1,407 tok/s`, **`4,993 MB` peak VRAM**, **`best_loss = 0.018`** (final `0.034`, `aux = 1.497`). Maintained exact identity nuance & fluent multi-sentence English conversation; wrote lines 1–51 of the playable Arrow-key **3D Tornado Chaser** (`demos/v5_1b_moe_tornado_chaser.html`, `3,638` chars, `18.0 tok/s` at `2.04` avg loops; 4-line syntax slip at line 52 after ~0.96 epoch) and lines 1–63 of the zero-banding adaptive-step **Realistic GLSL Black Hole** (clipped ~20 tokens before `</html>` at `max_seq_len=2048`). Published at `https://huggingface.co/VoidOSS/Universe-LM-v5-1B-MoE`.
- **Verified Head-to-Head Benchmark vs `Qwen3-1.7B` & `Qwen3-4B` (`bench_vs_qwen3.py`, 1× RTX 4060 Ti 8 GB, live browser visual QA):**
  - **Universe-LM-v5-1B (`1.05B unique / 315.4M active / 3.13B–4.17B eff`):** **`2/2` runnable (`0` console errors)**, `2,966–3,043 MB` peak VRAM, `18.3–21.8 tok/s` adaptive (`1.91`–`2.30` avg loops) — rendered a live **WebGL GLSL Raymarched Black Hole** (`demos/v5_1b_moe_blackhole.html`, `3,408` chars, `closed_html=True`, warped starfield + Einstein photon ring + accretion disk; shows raymarch banding in horizon) and a clean **3D Voxel Castle** (`2,563` chars, `0` console errors; prompt asked for forest island).
  - **`Qwen/Qwen3-1.7B` (`1.7B dense` BF16):** `0/2` runnable (`4,181 MB` peak VRAM, `32.3–32.6 tok/s`) — both crashed on `THREE.OrbitControls is not a constructor` (removed CDN path) and rendered blank.
  - **`Qwen/Qwen3-4B` (`4.0B dense` 4-bit NF4):** `0/2` runnable (`2,818 MB` peak VRAM, `20.5–20.6 tok/s`) — both crashed on `THREE.OrbitControls is not a constructor` and rendered blank. Published at `https://huggingface.co/VoidOSS/Universe-LM-v5-1B-MoE`.


