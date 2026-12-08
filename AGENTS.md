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

## RESUME POINT — read this first in every new session
- **Main checkpoint (the one we keep working on): `checkpoints/universe_v4_750m.pt` on `gpupc` (`C:\Users\user\BTT\checkpoints\`) — `757.5M unique / ~2.23B effective (high, 3 loops) / ~2.97B effective (max, 4 loops)`.** Also published to Hugging Face as `VoidOSS/Universe-LM-v4-750M` together with its tokenizer. Always resume from it; never start a 750M run from scratch.
- Resume command: `python -u train_universe_v4.py --scale 750m --resume checkpoints/universe_v4_750m.pt --time_budget_s <seconds> --batch_size <bs> --seq_len <len>`. The matching tokenizer must stay at `data/v4_universe_bpe_8k.json` (copy it from `checkpoints/universe_v4_750m_tokenizer.json` or the HF repo); do **not** retrain it.
- Current training state: `~1.47M` cumulative tokens, best logged loss `0.262`, `5,708 MB` peak VRAM at `bs=2, seq_len=512`.
- **Next run (requested by Talmeez): test generalization and raise the sequence length to 1024.** Plan: `--seq_len 1024` (`max_seq_len` is already 1024). Memory is the catch: `bs=2` at 512 already peaks at `5,708 MB` and `bs=3` spilled into shared memory at `6,453 MB`, so start with `--batch_size 1` (same tokens per step) and check peak VRAM stays under ~6.2 GB before committing to a full sprint. Generalization test = evaluate on prompts/templates that never appear in training (new Three.js prompts, new bug types, new reasoning questions) and report pass rates next to the in-distribution numbers.
- Always report both unique and effective parameters, give a 60-second ETA update during any run, and keep the 8 GB GPU-resident rule (no PCIe offloading).

- [ ] **Next:** longer multi-million-token run from the resume point above on full `Bespoke-Stratos-17k` + `OpenThoughts-114k` + Three.js + Python tool trajectories.
