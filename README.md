# Universe-LM

A from-scratch Transformer that tries to get more intelligence without more parameters, built to train and run **entirely inside an 8 GB GPU** (RTX 4060 Ti, zero CPU/PCIe offloading). Internal codename: `BTT` (Better Than Transformer).

Copyright (c) 2026 Talmeez Ahmad. MIT licensed.

> Status: research prototype. Everything below was measured on one RTX 4060 Ti, but the models are trained on **tiny token budgets** (~1.5M tokens for the 757.5M model). Treat the numbers as proof the engineering works, not as proof of a strong language model.

## What it is

Real token-by-token attention is kept. Everything around it is made cheaper:

- **2x compressed attention** (`d_attn = d_model // 2`) with full RoPE positions on every token.
- **16-token crisp local window + 2-to-1 blended long-range KV** (older token pairs are fused by a learned gate).
- **Looped core with a shared, anti-contamination 2-chunk KV cache** (`Base KV` written once on loop 0; `Deep KV` written only by loops 1+).
- **Four reasoning gears** that change how many loops run: `low=1`, `medium=2`, `high=3`, `max=4`.
- **Loop-1 draft head** (trained with CE + KL) for lossless self-speculative decoding, no second model.
- **BTT-Adam v2**: factored second moment, packed INT4 momentum, BF16/INT8 stochastic rounding (no FP32 master weights), cautious updates.
- **GPU-resident INT8 linear layers** and 128-token chunked LM-head loss.
- **Sequence packing** (no padding waste).

Details in plain English: [ARCHITECTURE.md](ARCHITECTURE.md). Plan and rules: [PLAN.md](PLAN.md), [AGENTS.md](AGENTS.md).

## Measured results

Same-size head-to-head on TinyShakespeare bytes (400 steps, `T=512`, ~9.6-9.8M unique params):

| Model + optimizer | Unique / effective params | Val loss | Weight+opt VRAM | KV cache (T=1024) |
|---|---|---:|---:|---:|
| Stock Transformer + AdamW | 9.84M / 9.84M | 1.6424 | 112.5 MB | 4,608 KB |
| Universe-LM v4 BF16 + BTT-Adam v2 | 9.57M / 28.21M | 1.5426 | 23.2 MB | 2,340 KB |
| Universe-LM v4 INT8 + BTT-Adam v2 | 9.57M / 28.21M | 1.5508 | 14.3 MB | 2,340 KB |

Largest step that fit in 8 GB (single forward/backward/optimizer step, not a converged run): Stock + AdamW tops out at 427.9M params (8,185 MB); Universe-LM INT8 + INT4 momentum stepped **2.23B unique / 6.64B effective in 7,905 MB**.

The 757.5M-unique model (`~2.23B effective` at `high`, `~2.97B` at `max`) trains at 5,708 MB peak (`bs=2`, `seq_len=512`).

### What the 757.5M checkpoint can and cannot do (honest)

- 20/20 unseen ghost-file prompts produce a syntactically valid `edit_file` call, but only **4/20 edit files that then pass their unit tests**.
- It writes a complete, animated Three.js scene that renders in a browser with no console errors (see `demos/`), but it hit the 768-token cap a few tokens before `</html>`, and the demo here has those last characters closed by hand.
- Reasoning text starts with "Okay, let's try to figure out this problem..." and then degenerates into repetition. Total training so far is ~1.47M tokens.
- Decode speed with self-speculative decoding depends on how predictable the text is: `high` ran at 31.6 tok/s on code (94.8% draft acceptance) but about 12 tok/s on reasoning text (~40% acceptance).
- Known bug found late: the training script used to retrain its BPE tokenizer on every run, which can reassign token ids under a resumed checkpoint. Fixed (`--resume` now reuses the saved tokenizer, which ships with the checkpoint), but the earlier sprints of the 757.5M weights were affected.

## Checkpoint

`VoidOSS/Universe-LM-v4-750M` on Hugging Face (weights + the matching tokenizer). This is the main checkpoint to resume from.

## Run it

Requires PyTorch with CUDA (developed on `2.5.1+cu121`).

```bash
python -m tests.test_v4                 # 7 QA tests (causality, KV parity, speculative parity, optimizer, INT8, 250M/750M step)
python benchmark_v4.py                  # head-to-head vs a stock Transformer
python probe_v4_ceiling.py              # 8 GB parameter ceiling
python train_universe_v4.py --scale 750m --resume checkpoints/universe_v4_750m.pt --time_budget_s 600 --batch_size 2 --seq_len 512
```

Training data (Bespoke-Stratos R1 traces, generated Three.js scenes, generated Python bug-fix tasks, and a small private replay set) is built by the scripts; the private replay text is not included.

## Why Cosmic was shut down

This project replaces Cosmic, a zero-attention architecture that kept forgetting its prompt. Post-mortem: https://github.com/TerminalDev-1/Cosmic
