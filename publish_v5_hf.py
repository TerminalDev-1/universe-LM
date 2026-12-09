# Copyright (c) 2026 Talmeez Ahmad
"""Publish Universe-LM v5 1B MoE checkpoint + matching tokenizer + Three.js demo + model card to Hugging Face."""
from huggingface_hub import HfApi

REPO_ID = "VoidOSS/Universe-LM-v5-1B-MoE"
CARD = """---
license: apache-2.0
tags:
  - universe-lm
  - looped-transformer
  - moe
  - multi-head-latent-attention
  - adaptive-looping
  - custom-architecture
  - pytorch
  - int8
  - low-vram
---

# Universe-LM v5 (1B Sparse MoE)

**1.05B unique parameters (`315.4M` active per token) / `3.13B` effective parameters (3 loops) / `4.17B` effective parameters (4 loops).**
Copyright (c) 2026 Talmeez Ahmad.

## Architecture (Universe-LM v5)
- **Full `T × T` Compressed Latent Attention (`btt/attention.py`):** Zero `T/2` pair-blending; compresses `K` and `V` into a single compact latent vector (`d_latent = 192`) + shared decoupled RoPE key (`d_rope = 32`) with decode-time Matrix Absorption (`2.24e-08` max diff vs full SDPA) and an anti-contamination 2-chunk (`Base + Deep`) latent cache.
- **Native Integrated Drafting & Adaptive Looping:** Zero separate draft head or adapter — all loops share `final_norm + lm_head`, paired with a learned per-token `halt_gate` for adaptive early-exit decoding.
- **Sparse SwiGLU MoE (`8 Experts / Top-2 active`):** Single-sort fast dispatch with Switch/Mixtral load-balancing auxiliary loss.
- **100% Pure 8 GB GPU-Resident Training (Zero Pinned RAM / Zero PCIe Offloading):** `Int8Linear` weights (`1 B/param`) + `BTT-Adam v2` packed INT4 momentum (`~0.52 B/param`) + per-layer gradient checkpointing + 128-token chunked LM-head loss.

## Training Summary (105-Minute From-Scratch Checkpoint on 1× RTX 4060 Ti 8 GB)
- **Steps / Tokens:** `2,081` steps / **`8.52M` packed `seq_len=1024` tokens** (`bs=4, grad_accum=1`, 30m @ `6e-4` + 15m @ `2e-4` + 60m detached conversation + replay-mixed resume @ `1.5e-4`, `~1,337 tok/s`)
- **VRAM:** **`4,523 MB` peak VRAM** (`1,016 MB` INT8 weights + `522 MB` INT4 optimizer state — zero WDDM spillover)
- **Loss:** `9.304 →` **`0.195`** (45m narrow-domain best) / **`0.647`** (60m general-conversation replay-mixed sprint best; final mixed batch `2.040`, `aux = 1.417`)
- **Corpus:** General multi-turn conversation (`HuggingFaceTB/smoltalk`, 2,500 examples), DeepSeek-R1 distilled reasoning traces (`bespokelabs/Bespoke-Stratos-17k`), 4 museum-grade Three.js 3D WebGL scene archetypes, Python `edit_file` ghost-file tool-calling trajectories, and technical replay mixing.

## Live Browser-Verified Three.js Render (45m Milestone, Zero Hand-Edits)
![Universe-LM v5 1B MoE Live Three.js Render](v5_1b_moe_render.png)

## Files
- `universe_v5_1b_moe.pt` — checkpoint (`{"cfg", "model", "vocab_size", "eos_id", "step", "cum_tokens", "best_loss"}`, INT8 weights stored as `w_q`/`w_scale`).
- `universe_v5_1b_moe_tokenizer.json` — the exact 8,192-vocab BPE tokenizer matching these weights. **Always reuse this file when resuming.**
- `v5_1b_moe_threejs.html` — raw Three.js HTML scene generated live during post-training QA (`closed_html=True`, `2,338` chars).
- `v5_1b_moe_render.png` — live WebGL browser screenshot from the 45m milestone.

## Load
```python
import torch
from btt.attention import UniverseV5Config, UniverseV5Model

ckpt = torch.load("universe_v5_1b_moe.pt", weights_only=True)
model = UniverseV5Model(UniverseV5Config(**ckpt["cfg"])).to("cuda", dtype=torch.bfloat16).eval()
model.load_state_dict(ckpt["model"])
model.enable_eval_weight_cache(True)  # optional fast inference cache
out, _, stats = model.generate_adaptive(prompt_ids, max_new_tokens=256, halt_threshold=0.55, eos_id=ckpt["eos_id"])
```

## Honest Early-Checkpoint QA (8.52M Tokens From Scratch)
This is a 105-minute from-scratch base checkpoint (the default resume target for Universe-LM v5), not a finished assistant:
- **Three.js 3D WebGL:** Generates a full `<!DOCTYPE html> ... </html>` animated Three.js scene (`2,338` chars, `has_three=True`, `closed_html=True`) at **`24.7 tok/s` adaptive** (`1.47` avg loops — faster than `21.7 tok/s` / `1.69` loops at 3.71M tokens). *(Note: the 45m checkpoint rendered with zero console errors; the 8.52m sample had one numeric token typo `0.secutive` on line 34 after adding `smoltalk` conversation data.)*
- **Adaptive Looping Verified Live Across 3 Domains:** Automatically routed structured Three.js code to **`1.47` avg loops** (`24.7 tok/s`), math reasoning to **`2.26` avg loops** (`16.3 tok/s`), and open-ended conversation to **`2.85` avg loops** (`12.9 tok/s`).
- **Python `edit_file` Tool-Calling (20 unseen files):** `19/20` valid `edit_file` syntax, `0/20` unseen unit-test passes yet at 8.52M tokens.
- **General Conversation & Reasoning:** At 8.52M tokens from random initialization (~0.04% of Chinchilla-optimal for a 1B-class model), open-ended English conversation and R1 math reasoning are still early/noisy and need much longer multi-million-token training runs.

Copyright (c) 2026 Talmeez Ahmad.
"""


def main():
    api = HfApi()
    print("Authenticated as:", api.whoami().get("name"), flush=True)
    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True, private=False)
    api.upload_file(
        path_or_fileobj=CARD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Add Universe-LM v5 1B MoE model card",
    )
    api.upload_file(
        path_or_fileobj="checkpoints/universe_v5_1b_moe_tokenizer.json",
        path_in_repo="universe_v5_1b_moe_tokenizer.json",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Add matching 8k BPE tokenizer",
    )
    api.upload_file(
        path_or_fileobj="demos/v5_1b_moe_threejs.html",
        path_in_repo="v5_1b_moe_threejs.html",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Update Three.js QA generation sample (105m, 8.52M tokens)",
    )
    api.upload_file(
        path_or_fileobj="demos/v5_1b_moe_render.png",
        path_in_repo="v5_1b_moe_render.png",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Keep live WebGL browser render screenshot",
    )
    api.upload_file(
        path_or_fileobj="checkpoints/universe_v5_1b_moe.pt",
        path_in_repo="universe_v5_1b_moe.pt",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Update Universe-LM v5 1B MoE checkpoint (105m, 8.52M tokens, step=2081, smoltalk + replay)",
    )
    print("Repo files:", api.list_repo_files(REPO_ID, repo_type="model"), flush=True)
    print(f"DONE: https://huggingface.co/{REPO_ID}", flush=True)


if __name__ == "__main__":
    main()
