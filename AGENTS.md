# Universe-LM (Internal Codename: BTT / Better Than Transformer) — Agent Instructions & Project Status

Copyright (c) 2026 Talmeez Ahmad

## Project Overview
**Universe-LM** (internal package/codename `BTT`) is a from-scratch Transformer architecture and custom optimizer (`BTT-Adam`) built to prove that **Transformers can scale intelligence without blindly scaling raw parameter count** — outperforming a stock Transformer + stock AdamW stack in intelligence, VRAM efficiency, and inference efficiency on an **8 GB GPU** (`gpupc`, NVIDIA GeForce RTX 4060 Ti, 8,188 MiB total / ~7,577 MiB usable), **100% resident in GPU VRAM (zero PCIe offloading)**.

## Mandatory Reporting Rule (All Future Sessions)
- **Always List Effective Parameters:** Whenever referencing, logging, benchmarking, or reporting the size of any BTT model in chat, scripts, checkpoints, or docs, **ALWAYS explicitly list BOTH the Unique Parameters and the Effective Parameters** (e.g., `30.02M unique / ~90.1M effective` at `3` loops, or `902.2M unique / ~2.71B effective`). Never report only unique parameter count without the effective parameter count alongside it.

## Core Architecture (BTT v2 — Verified Winner)
- **2× Compressed Attention Layers (`d_attn = d_model // 2`) with Full RoPE Positions:** Halves `Q/K/V/O` weight VRAM, attention compute, and attention activations while applying exact full-resolution RoPE at every token position (`0..T-1`), reinvesting saved parameters into wider SwiGLU MLPs.
- **Hybrid Crisp Local Window (`W=16`) + 2-to-1 Blended Long-Range KV:** Last 16 tokens stay 100% unblended for razor-sharp local syntax/spelling; older completed pairs are fused 2-to-1 by a learned gated pair-blender (`T × (T/2)` long-range memory).
- **Looped Transformer Core + Per-Loop Gradient Checkpointing + Shared KV Cache:** `L_unique` layers looped `K` times with per-loop step embeddings and input anchors. Single shared KV cache per unique layer (**3.94× smaller** than same-layer Stock, **11.8× smaller** than same-depth Stock at `K=3`, **15.75× smaller** at `K=4`), refined in-place across loops and reused across loops at decode. Per-loop checkpointing keeps peak training VRAM **lower than an unlooped Stock Transformer**.
- **Loop-1 Draft Head + Lighter Auxiliary Loss (`0.10 CE + 0.08 KL`):** Enables lossless self-speculative decoding without a second model while letting Loops 2–3 think deeper.

## Custom Optimizer (`BTT-Adam`)
- Forked AdamW engineered for 8 GB GPUs (`btt/optim.py`):
  - Factored row/column second moment for 2D weight matrices.
  - Per-block INT8 quantized first moment (`m`).
  - Direct BF16 updates with unbiased stochastic rounding (no FP32 master weights).
  - Cautious updates (`m * g > 0` masking, density clamped `>= 0.25`).

## Environment & Hardware
- **Local workspace:** `c:\Users\gamer\Desktop\AI projects\BTT`
- **Remote GPU host:** `gpupc` (`192.168.1.56`, RTX 4060 Ti 8 GB, PyTorch `2.5.1+cu121`, BF16 supported). All training and GPU benchmarks run on `gpupc` (`C:\Users\user\BTT`).

## Verified v2 Benchmark Results (`gpupc`, TinyShakespeare Byte-Level, 400 steps, ~9.6–9.8M unique params)
| Model + Optimizer | Unique Params | Eff. Layers | Val Loss | Val PPL | Peak Train VRAM | Weight + Opt VRAM | KV Cache (`T=1024`) | Decode `tok/s` | Draft Accept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Stock Transformer + Stock AdamW** | 9.84M | 6 | 1.6514 | 5.21 | 702.1 MB | 112.5 MB (`37.5 + 75.0`) | 4,608 KB | 212.0 | — |
| **2. BTT v2 (2×Attn 6L×3) + Stock AdamW** | **9.57M** | 18 | 1.6055 | 4.98 | 843.6 MB | 109.5 MB (`36.5 + 73.0`) | **1,170 KB (3.94× smaller)** | 37.1 std / **52.9 spec (1.42×)** | 76.0% |
| **3. BTT v2 (2×Attn 6L×3) + BTT-Adam (BF16)** | **9.57M** | 18 | **1.5555** | **4.74** | **640.5 MB** | **27.7 MB (`18.3 + 9.4`, 4.06× smaller)** | **1,170 KB (3.94× smaller)** | 37.7 std / **52.6 spec (1.39×)** | 72.9% |

## Status & Next Milestones
- [x] Architecture & optimizer specification locked (`PLAN.md`, `ARCHITECTURE.md`)
- [x] BTT v1 baseline + BTT v2 + BTT v2.1 (`Static KV` + `Fused QKV/SwiGLU`) + **Universe-LM v4** (`Option B 2-Chunk Anti-Contamination KV` + `128-Token Chunked LM-Head Loss` + `BTT-Adam v2 Packed INT4 Momentum` + `100% GPU-Resident Int8Linear Weights`) implemented
- [x] **6/6 Universe-LM v4 QA tests passed on `gpupc` (`tests/test_v4.py`):** `0.0` causality leak, **`2.38e-07` exact Train-vs-Decode zero-contamination parity** on Base KV, `1.97×`/`7.88×` 2-chunk KV savings, FP32 speculative parity, **`14.20×`–`15.3×` smaller optimizer state**, and `1.86×` smaller INT8 weights.
- [x] **Verified Universe-LM v4 Head-to-Head (`benchmark_v4.py`, TinyShakespeare 400 steps):**
  - Stock + AdamW (`9.84M unique / 9.84M effective`): `1.6424` val loss (`5.17` PPL), `112.5 MB` weight+opt, `687.3 MB` peak VRAM.
  - **Universe-LM v4 BF16 + BTT-Adam v2 INT4 (`9.57M unique / 28.21M effective`):** **`1.5426` val loss (`4.68` PPL)**, **`23.2 MB` weight+opt (`4.85×` smaller, `15.3×` smaller opt state)**, `680.7 MB` peak VRAM, `2,340 KB` zero-contamination 2-chunk KV.
  - **Universe-LM v4 INT8 Weights + BTT-Adam v2 INT4 (`9.57M unique / 28.21M effective`):** **`1.5508` val loss (`4.72` PPL — still beats Stock AND v2 BF16!)**, **`14.3 MB` weight+opt (`7.87×` smaller!)**, **`670.7 MB` peak VRAM**.
- [x] **Verified Universe-LM v4 100% GPU-Resident 8 GB Ceiling (`probe_v4_ceiling.py`, ZERO PCIe offloading):**
  - Stock + AdamW hits wall at `427.9M unique / 427.9M effective` (`8,185 MB`).
  - **Universe-LM v4 BF16 + INT4-m:** `1.17B unique / 3.46B effective` in `5,840 MB`.
  - **Universe-LM v4 INT8 + INT4-m:** `1.84B unique / 5.48B effective` in `6,583 MB` (1 GB free inside WDDM!), and **`2.23B unique / 6.64B effective` in `7,905 MB`** (**5.2× more unique / 15.5× more effective than Stock on ONE 8 GB GPU!**).
- [x] **BTT v2.1 Fast-Decode Verified (`bench_decode.py`):** Self-speculative decode hit `96.5 tok/s` (+21.4% over same-depth Stock 18L's `79.5 tok/s`).
- [x] **BTT v3 Experimental Ghost-File Tool-Calling & Multi-Capability Pipeline Verified (`v3_ghost_harness.py`, `train_v3_multicap.py`).**
- [x] **Universe-LM v4 4-Gear Reasoning Effort (`low=1L`, `medium=2L`, `high=3L`, `max=4L`) + 255.7M & 757.5M Unique Scale Runs Verified (`train_universe_v4.py`, 7/7 `tests/test_v4.py` passed):**
  - **Run 1 (`255.7M unique / ~743M eff (high) / ~0.99B eff (max)`):** `4,813 MB` peak VRAM (`256 MB` INT8 weights + `127 MB` INT4 opt, `bs=6`, `~1.12M` cumulative packed tokens) → `loss` dropped `9.26 → 1.30`, **generated a complete, zero-error, animated Three.js 3D WebGL scene verified live in the browser**, and hit **`20/20` valid `edit_file` syntax / `10/20` unseen Python ghost-file unit tests PASSED** (`checkpoints/universe_v4_250m.pt`). Decode speeds: `low=55.1`, `medium=26.1`, `high=17.1`, `max=12.7 tok/s`.
  - **Run 2 (`757.5M unique / ~2.23B eff (high) / ~2.97B eff (max)`):** `5,708 MB` peak VRAM (`743 MB` INT8 weights + `375 MB` INT4 opt, `bs=2`, `~1.47M` cumulative tokens, **`loss: 9.40 → 0.262`**, saved `checkpoints/universe_v4_750m.pt`) → hit **`20/20` (100%) valid `edit_file` syntax**, `6/20` edits applied, `4/20` unseen Python unit tests PASSED, **fast-eval cached weights + self-speculative `gamma=5` (measured on the Three.js code generation, `94.8%` accept) took `high` (`~2.23B eff`) from `10.7 → 31.6 tok/s` and `low` from `32.9 → 57.5 tok/s`; on noisy R1 reasoning text acceptance fell to ~40% and `high`/`max` only reached `11.9`/`10.1 tok/s`** (speedup depends on how predictable the text is), and generated a museum-grade architectural Three.js sculpture (smooth 64×64 sphere + 3 precision gyroscope rings + `PCFSoftShadowMap` floor shadow on warm `#f2eee7` sandstone studio backdrop; it hit the 768-token cap 6 tokens before `</html>`, so `demos/` closes those last characters by hand).
- [x] **Known pipeline bug found & fixed (2026-12-08):** `train_universe_v4.py` used to **retrain the BPE tokenizer on every run** and overwrite `data/v4_universe_bpe_8k.json`. Because the corpus changed between sprints (Three.js scene templates were edited), token ids could shift under the resumed weights; the step-1 loss jump to `7.77` at the start of the 15-min sprint (vs `2.5` at the end of the previous one) is consistent with that, and it also means the earlier "adapting to new scenes" explanation was probably wrong. Fix: `--resume` now **loads** the saved tokenizer (and raises if it is missing), and the trainer copies the tokenizer next to each checkpoint. The tokenizer matching the final 750M weights is `checkpoints/universe_v4_750m_tokenizer.json` (copy of `data/v4_universe_bpe_8k.json`, written 18:04 at the start of the final sprint).
- [x] **Universe-LM v5 (Compressed Latent `Attention` + Native Integrated Drafting + Adaptive Looping) Implemented & Benchmarked (`btt/attention.py`, `tests/test_v5.py`, `benchmark_v5.py`):**
  - **Architecture:** Full `T × T` Multi-Head Latent Attention (`Attention`) with single compressed KV latent vector (`c_kv`, `d_latent=64`) + decoupled shared RoPE (`k_rope`, `d_rope=16`), decode-time Matrix Absorption (`2.24e-08` max diff vs full SDPA), 2-chunk anti-contamination Base/Deep latent cache (`3.58e-07` Base parity), **zero separate draft head/adapter** (all loops share `final_norm + lm_head`), and learned per-token `halt_gate` for Adaptive Early-Exit Looping.
  - **7/7 QA Tests Passed on `gpupc` (`tests/test_v5.py`):** `0.0` causality leak, `2.24e-08` Matrix Absorption exactness, `3.58e-07` zero Base contamination, `1,920 KB` full `T × T` latent KV (`2.40×` smaller than Stock 6L, `7.20×` smaller than Stock 18L, smaller than v4's `2,340 KB` `T/2`), exact zero-head self-speculative & adaptive parity, `0.0` grad-ckpt exactness, and `1.91×` smaller INT8 weights.
  - **Verified Head-to-Head (`benchmark_v5.py`, TinyShakespeare 400 steps, `gpupc`):**
    - Stock + AdamW (`9.84M unique / 9.84M effective`): `1.6426` val loss (`5.17` PPL), `11.0s`, `687.3 MB` peak VRAM, `112.6 MB` weight+opt, `4,608 KB` KV (`T=1024`), `209.8` std `tok/s`.
    - Universe-LM v4 (`9.57M unique / 28.21M effective`): `1.5426` val loss (`4.68` PPL), `111.1s`, `680.7 MB` peak VRAM, `23.2 MB` weight+opt, `2,340 KB` `T/2` KV, `48.4` std / `58.5` spec `tok/s` (`67.6%` accept).
    - **Universe-LM v5 `Attention` (`9.84M unique / 29.31M effective`, `d_latent=64, d_rope=16, anchor=0.85`):**
      - *Equal steps (400 steps):* `1.5966` val loss (`4.94` PPL), **`58.0s` train time (`1.92×` faster than v4!)**, **`583.2 MB` peak VRAM**, `23.8 MB` weight+opt, **`1,920 KB` full `T × T` KV**, **`50.5` std / `97.1` zero-head spec (`83.1%` accept) / `89.8` adaptive (`1.67` avg loops, `[75, 19, 33]`)**.
      - *Equal wall-clock time (760 steps, `109.6s` vs v4's `111.1s`):* **`1.4425` val loss (`4.23` PPL — crushes v4's `1.5426` by `-0.10` and Stock's `1.6426` by `-0.20`!)**, `583.2 MB` peak VRAM, `1,920 KB` full `T × T` KV, **`84.2` zero-head spec (`68.8%` accept) / `75.9` adaptive (`1.96` avg loops, sharp bimodal `[63, 6, 58]`)**.
    - **Ablations ruled out:** widening `d_latent=96, d_rope=32, d_ff=1024` (`9.86M / 29.37M`) gave `1.5990` val loss / `3,072 KB` KV / `63.6` spec `tok/s`; scaling `w_uk`/`w_uv` init up gave `1.6274` val loss. Confirmed `d_latent=64, d_rope=16, std=0.02` is the cleanest winner.
  - **Verified v5 8 GB Ceiling with Per-Layer Checkpointing + Per-Row INT8 Gradients (`probe_v5_ceiling.py`, `gpupc`):**
    - Zero-spillover pure-VRAM ceiling (`seq_len=256, bs=1`): `BF16 + INT4-m` **`1.29B unique / 3.84B eff`** (`6,415 MB`, `2.09s/step`); `INT8 + INT4-m + INT8-grad` **`2.58B unique / 7.71B eff` (3L) / `10.27B eff` (4L)** in **`6,289 MB`** at **`7.93s/step`** (**6.0× more unique / 18.0× more effective** than Stock's `427.9M` ceiling, zero WDDM spillover!).
    - Zero-spillover pure-VRAM full **`seq_len=1024, bs=1`** scaling (`INT8 + INT4-m + INT8-grad`): **`927.8M / 2.75B eff`** (`2,817 MB`, `3.41s/step`), **`1.38B / 4.12B eff`** (`3,783 MB`, `5.06s/step`), **`1.90B / 5.67B eff`** (`5,240 MB`, `6.93s/step`), and **`2.30B / 6.85B eff` (3L) / `9.13B eff` (4L)** (`6,101 MB`, `8.36s/step`, `44.0 MB` full `T × T` KV)!
  - **Verified v5 Sparse SwiGLU MoE (`8E/Top-2`) + Single-Sort Dispatch + Fast BF16-Scale INT4/BF16 Grads (`probe_v5_ceiling.py --moe`, `profile_v5_moe.py`, 9/9 `tests/test_v5.py` + 7/7 `tests/test_v4.py` passed, ZERO Pinned RAM / ZERO PCIe Offloading, Full `seq_len=1024`):**
    - **`1.05B unique` (`315M` active) / `3.13B eff` (3L) / `4.17B eff` (4L):** **`1,905 tok/s`** (`bs=4×4`, `4,716 MB` peak VRAM) and **`1,976 tok/s`** (`bs=8×2`, `5,959 MB` peak VRAM) with `grad_bits=16`.
    - **`1.93B unique` (`571.5M` active) / `5.77B eff` (3L) / `7.69B eff` (4L):** `3,381 MB` peak VRAM, `21.0 MB` KV.
    - **`2.96B unique` (`881M` active) / `8.84B eff` (3L) / `11.79B eff` (4L):** **`540 tok/s`** (`bs=2×4`, `6,495 MB` peak VRAM, **5.5× faster** after MoE single-sort + fast INT4-grad + `grad_accum`), `24.8 MB` KV.
    - **`3.49B unique` (`1.04B` active) / `10.44B eff` (3L) / `13.92B eff` (4L):** `5,842 MB` peak VRAM, `29.2 MB` KV.
    - **`3.76B unique` (`1.12B` active) / `11.24B eff` (3L) / `14.99B eff` (4L):** **`6,247 MB` peak VRAM, `31.5 MB` KV** (**8.8× more unique / 26.3×–35.0× more effective** than Stock's `427.9M` ceiling on ONE 8 GB GPU!).
    - **Pre-training safety audit fixes verified (`tests/test_v5.py` Test 9):** opt-in `cache_eval_weights=False` default (prevents silent 2× BF16 eval OOM on 1B–3B), BF16 scales in `quantize_blocks_int4_fast`/`quantize_per_row_int8_fast` (prevents FP16 underflow on small `1e-6` grads), per-tensor `max_grad_norm` clipping inside `BTTAdam.step()` for `Int8Linear` weights, deduplicated `BTTAdam.zero_grad()`, and `max_new_tokens=0` / `max_seq_len` generation bounds clamping.

## RESUME POINT — read this first in every new session
- **Main checkpoint (NEW default resume target): `checkpoints/universe_v5_1b_moe.pt` on `gpupc` (`C:\Users\user\BTT\checkpoints\`) — Universe-LM v5 1B Sparse MoE (`1.05B unique` / `315.4M active` / `3.13B effective` at 3 loops / `4.17B effective` at 4 loops).** Also published to Hugging Face as `VoidOSS/Universe-LM-v5-1B-MoE` together with its tokenizer (`checkpoints/universe_v5_1b_moe_tokenizer.json`). Always resume from it; never start a 1B MoE run from scratch.
- Resume command: `python -u train_universe_v5.py --resume checkpoints/universe_v5_1b_moe.pt --time_budget_s <seconds> --batch_size 2 --grad_accum 2 --seq_len 2048 --lr 1e-4`. The matching tokenizer must stay at `data/v5_universe_bpe_8k.json` (copy from `checkpoints/universe_v5_1b_moe_tokenizer.json` or the HF repo); `--resume` loads it and never retrains it.
- Current training state (215-min total: 30m @ `6e-4` + 15m @ `2e-4` + 60m `smoltalk` @ `1.5e-4` + 35m Identity/Chat/Three.js @ `1.2e-4` + 20m Doc-Masked Voxel 3D @ `1.0e-4` + 30m `2048`-ctx WebGL Black Holes + Voxels @ `1.2e-4` + 25m `2048`-ctx 3D Shaders + Compact Black Hole + Chat @ `9e-5`): `3,715` steps, **`17.55M` cumulative packed tokens**, **`best_loss = 0.017`** (final step `0.213`, `aux = 1.490`), **`1,407 tok/s`**, **`4,994 MB` peak VRAM** (`1,016 MB` INT8 weights + `522 MB` INT4 opt, zero WDDM spillover).
- **Verified Head-to-Head Benchmark (`bench_vs_qwen3.py`, 1× RTX 4060 Ti 8 GB, live browser visual QA on all 6 outputs):**
  - **Universe-LM-v5-1B (`1.05B unique / 315.4M active / 3.13B–4.17B eff`):** **`2/2` runnable (`0` console errors!)**, `2,966–3,043 MB` peak VRAM, `18.3–21.8 tok/s` adaptive (`1.91` avg loops Voxel / `2.30` avg loops Black Hole). Rendered a live **WebGL GLSL Raymarched Black Hole** (`demos/v5_1b_moe_blackhole.html` & `demos/v5_1b_moe_blackhole.png`, `3,408` chars, `closed_html=True`, warped starfield + Einstein photon ring arc + accretion disk, with honest note of step-banding across the horizon) and a clean **3D Voxel Castle** (`demos/bench_universe_v5_voxel_forest.html`, `2,563` chars, `0` console errors; prompt asked for forest island).
  - **`Qwen/Qwen3-1.7B` (`1.7B dense` BF16):** `0/2` runnable (`4,181 MB` peak VRAM, `32.3–32.6 tok/s`) — both crashed immediately on `THREE.OrbitControls is not a constructor` (removed `examples/js/` CDN path) and rendered blank white.
  - **`Qwen/Qwen3-4B` (`4.0B dense` 4-bit NF4):** `0/2` runnable (`2,818 MB` peak VRAM, `20.5–20.6 tok/s`) — both crashed immediately on `THREE.OrbitControls is not a constructor` and rendered blank white / solid black.
- Post-training QA (at 17.55M tokens, `max_seq_len=2048`):
  - **Identity Nuance & Fluent Conversation Verified:** `"Who are you?"` → *"I am Universe-LM-v5-1B by Talmeez Ahmad."* (zero architecture dump); `"Describe your architecture."` → full `1.05B unique / 315.4M active / 3.13B–4.17B effective` architecture verbatim; `"Hey! Can you explain in simple terms how black holes form?"` → 100% fluent multi-sentence explanation with zero drift!
  - **Python `edit_file` Tool-Calling:** `19/20` valid syntax (`0/20` unseen unit tests passed yet).
- *(Previous archived v4 checkpoint: `checkpoints/universe_v4_750m.pt` / `VoidOSS/Universe-LM-v4-750M` — `757.5M unique / ~2.23B–2.97B eff`.)*
- Always report both unique and effective (plus active for MoE) parameters, give a 60-second ETA update during any run, and keep the 100% pure 8 GB GPU-resident rule (zero pinned RAM / zero PCIe offloading).

- [ ] **Next:** polish the GLSL black hole raymarcher (zero horizon banding, pure black event horizon), improve prompt-to-scene adherence across the 5 voxel worlds & 3D GLSL shaders, and continue longer `max_seq_len=2048` conversation + tool-calling sprints.
