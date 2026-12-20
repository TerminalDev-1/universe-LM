# Universe-LM

A from-scratch Transformer architecture engineered to scale intelligence **without** blindly scaling raw parameters — built to train and run **100% resident inside an 8 GB GPU** (RTX 4060 Ti, **zero pinned RAM, zero CPU/PCIe offloading**). Internal codename: `BTT` (Better Than Transformer).

Copyright (c) 2026 Talmeez Ahmad. Apache-2.0 licensed. See [LICENSE](LICENSE) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

> [!CAUTION]
> **ARCHIVED & SHUT DOWN — Effective immediately as of 12:11 p.m. (December 20, 2026)**
>
> **Both `Universe-LM` and `Cosmic` are permanently shut down and archived as of December 20, 2026 at 12:11 p.m.** (`BTT` was already long dead.) No further commits, training runs, bug fixes, or feature work are planned. This repository is read-only.

## Why This Project Is Shutting Down

| # | Reason | Details |
| :---: | :--- | :--- |
| **1** | **Done Working on It** | I simply don't feel like working on Universe-LM or Cosmic anymore. |
| **2** | **Burnout** | I'm burnt out from grinding away on these experiments and it's time to step back and reset. |
| **3** | **Not Accomplishing Enough** | Neither Universe-LM nor Cosmic is accomplishing enough for what I actually want to do in AI research. By late 2026, major open-weight releases and papers have already pushed far past what these solo 8 GB GPU runs were targeting—including looped + latent-attention models (**MoLT**, **HLA**), ultra-sparse hybrid MoEs (**Qwen4-35B-A3B**, **DeepSeek-V4.1-Flash-1214**), **Quantized Muon / NorMuon** optimizers, and full-stack **FP4/FP8** training parity. |
| **4** | **Ditched Claude → Moving to Gemini Helium** | I've ditched **Claude** completely and am moving forward with **Gemini Helium** instead—hopefully this will be a much better fit. |

### Why I Ditched Claude
On **December 18, 2026**, Anthropic published *"Expanding our safeguards on AI research,"* announcing that starting with its next-generation Opus model, Claude will **automatically refuse LLM pretraining requests by default** across all five core areas of independent AI research—regardless of model size:
- **Pretraining data**
- **Tokenizers**
- **Model architectures**
- **Optimizers**
- **Scaling**

General coding, non-LLM ML, most RL, and **Anthropic's own internal research models** are exempt. On top of that came the **November 12, 2026** usage-policy overhaul and sudden account bans/wrapper throttling, recurring outages and model error spikes through Nov–Dec 2026, and growing platform friction—making Claude unusable for serious independent architecture and pretraining work.

### Archive Notice
- **Status:** Shut down & archived (`TerminalDev-1/universe-LM` and `TerminalDev-1/Cosmic`; `BTT` was already long dead).
- **What stays:** Everything below is preserved **strictly as a historical archive** of past experiments, architecture notes, and benchmarks. Prior checkpoints remain hosted on Hugging Face under [`VoidOSS`](https://huggingface.co/VoidOSS).
- **What's next:** Moving on to something new with **Gemini Helium**.

---

## Historical Archive Below (Read-Only)

---

## Pretrained Checkpoints on Hugging Face

| Model | Architecture | Unique / Active / Effective Params | Peak Train VRAM | Hugging Face |
|---|---|---|---:|---|
| **Universe-LM v5 1B MoE** *(default resume)* | Full `T × T` Compressed Latent `Attention` + Adaptive Looping + `8E/Top-2` SwiGLU MoE (`seq=1024`) | **`1.05B` unique / `315.4M` active / `3.13B` eff (3L) / `4.17B` eff (4L)** | `4,530 MB` | [`VoidOSS/Universe-LM-v5-1B-MoE`](https://huggingface.co/VoidOSS/Universe-LM-v5-1B-MoE) |
| **Universe-LM v4 750M** *(archived)* | 2× Compressed Attn + `T/2` Pair-Blend + 4 Reasoning Gears (`seq=512`) | `757.5M` unique / `2.23B` eff (3L) / `2.97B` eff (4L) | `5,708 MB` | [`VoidOSS/Universe-LM-v4-750M`](https://huggingface.co/VoidOSS/Universe-LM-v4-750M) |

### Live Browser-Verified Three.js Render (`Universe-LM v5 1B MoE`, 100% Raw, Zero Hand-Edits)
Generated live after 45 minutes (`3.71M` tokens) of from-scratch training on 1× RTX 4060 Ti (`2,333` chars, `closed_html=True`, zero console errors, `21.7 tok/s` adaptive at `1.69` avg loops):

![Universe-LM v5 1B MoE Live Three.js Render](demos/v5_1b_moe_render.png)

---

## What Makes Universe-LM v5 Different

Full plain-English technical breakdown: **[ARCHITECTURE.md](ARCHITECTURE.md)** | Project rules & resume point: **[AGENTS.md](AGENTS.md)**.

- **Full `T × T` Compressed Latent `Attention` ([btt/attention.py](btt/attention.py)):** Keeps 100% exact token-by-token `T × T` attention (zero `T/2` pair-smearing) while compressing `K` and `V` into **one compact latent vector (`c_kv`)** + one tiny shared RoPE position key (`k_rope`). Runs native fused FlashAttention/SDPA in training/prefill and mathematically exact **Decode-Time Matrix Absorption** (`2.24e-08` max diff vs full SDPA) at single-token decode.
- **Anti-Contamination 2-Chunk Latent Cache (`Base` + `Deep`):** Loop 0 writes `Base Latent` once (strictly read-only afterward, `3.58e-07` exact parity); deeper loops refine `Deep Latent` cleanly.
- **Native Integrated Drafting + Adaptive Looping (Zero Separate Draft Head):** All loops share the exact same `final_norm + lm_head`. A tiny learned per-token `halt_gate` exits easy tokens early on Loop 1 (`1.69` avg loops on Three.js code) and routes harder reasoning tokens through deeper loops (`2.91` avg loops on math) automatically.
- **Sparse SwiGLU MoE (`8E/Top-2`) with Single-Sort Dispatch:** Standard Mixtral/DeepSeek-style MoE with zero per-expert `torch.where` GPU sync stalls.
- **100% Pure 8 GB GPU-Resident Training Stack ([btt/quant.py](btt/quant.py), [btt/optim.py](btt/optim.py)):** GPU-resident `Int8Linear` weights (`1 B/param`) + `BTT-Adam v2` packed INT4 momentum (`~0.52 B/param`, factored row/col variance, cautious updates) + per-layer gradient checkpointing + BF16/INT4 quantized gradients + 128-token chunked LM-head loss.

---

## Verified Benchmarks (`gpupc`, 1× RTX 4060 Ti 8 GB)

### 1. Head-to-Head vs Stock Transformer & v4 (TinyShakespeare, `T=512`)

| Model + Optimizer | Unique / Effective Params | Val Loss (PPL) | Train Time | Peak VRAM | KV Cache (`T=1024`) | Decode `tok/s` |
|---|---|---:|---:|---:|---:|---|
| **Stock Transformer (6L) + AdamW** | `9.84M` / `9.84M` | `1.6426` (`5.17`) | `11.0s` | `687.3 MB` | `4,608 KB` | `209.8` std |
| **Universe-LM v4 (`T/2`) + BTT-Adam v2** | `9.57M` / `28.21M` | `1.5426` (`4.68`) | `111.1s` | `680.7 MB` | `2,340 KB` (`T/2`) | `48.4` std / `58.5` spec |
| **Universe-LM v5 (`Attention`, 400 steps)** | `9.84M` / `29.31M` | `1.5966` (`4.94`) | **`58.0s` (1.92× faster)** | **`583.2 MB`** | **`1,920 KB` (Full `T×T`)** | **`97.1` spec (`83.1%`) / `89.8` adaptive (`1.67L`)** |
| **Universe-LM v5 (equal wall-clock time, 760 steps)** | `9.84M` / `29.31M` | **`1.4425` (`4.23`)** | **`109.6s`** | **`583.2 MB`** | **`1,920 KB` (Full `T×T`)** | **`84.2` spec / `75.9` adaptive (`1.96L`)** |

### 2. 100% Pure-VRAM 8 GB Scaling Ceiling (Zero Pinned RAM / Zero WDDM Spillover, `seq_len=1024`)
- **Stock Transformer + AdamW ceiling:** `427.9M` unique / `427.9M` effective (`8,185 MB`).
- **Universe-LM v5 Dense (`INT8-W + INT4-M + INT8-Grad`):** up to **`2.58B` unique / `7.71B` eff (3L) / `10.27B` eff (4L)** in **`6,289 MB`** (`2.30B` unique at full `seq_len=1024` in `6,101 MB`).
- **Universe-LM v5 Sparse MoE (`8E/Top-2`, `INT8-W + INT4-M + Fast BF16/INT4-Grad`):**
  - **`1.05B` unique (`315M` active) / `3.13B`–`4.17B` eff:** **`1,905–1,976 tok/s`** (`4.7–6.0 GB` VRAM)
  - **`2.96B` unique (`881M` active) / `8.84B`–`11.79B` eff:** **`540 tok/s`** (`6,495 MB` VRAM)
  - **`3.76B` unique (`1.12B` active) / `11.24B`–`14.99B` eff:** **`6,247 MB` VRAM** (**8.8× more unique / 26.3×–35.0× more effective than Stock on ONE 8 GB GPU!**)

---

## Run It

Requires PyTorch with CUDA (tested on `2.5.1+cu121`).

```bash
python -m tests.test_v5                 # 9/9 v5 QA tests (causality, absorption, KV, MoE, edge cases)
python -m tests.test_v4                 # 7/7 v4 QA tests
python benchmark_v5.py                  # Head-to-head v5 vs v4 vs Stock Transformer
python probe_v5_ceiling.py --moe        # 100% pure-VRAM 8 GB MoE ceiling probe
python train_universe_v5.py --resume checkpoints/universe_v5_1b_moe.pt --time_budget_s 900 --batch_size 4 --grad_accum 1 --seq_len 1024 --lr 1e-4
```

## Why Cosmic Was Replaced
Universe-LM replaces [Cosmic](https://github.com/TerminalDev-1/Cosmic), a zero-attention architecture that struggled with exact prompt binding and relied on CPU pinned-RAM offloading at 4B scale. Universe-LM keeps **real full `T × T` Transformer attention** while running **100% inside 8 GB GPU VRAM**.
