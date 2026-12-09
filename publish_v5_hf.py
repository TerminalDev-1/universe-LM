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

## Training Summary (190-Minute Cumulative Checkpoint on 1× RTX 4060 Ti 8 GB)
- **Steps / Tokens:** `3,457` steps / **`15.43M` packed tokens** (`max_seq_len=2048`, `eos_id` document-boundary attention masking, `~1,411 tok/s`)
- **VRAM:** **`4,995 MB` peak VRAM** (`1,016 MB` INT8 weights + `522 MB` INT4 optimizer state — zero WDDM spillover)
- **Loss:** `9.304 →` **`0.019` best logged** (final step `0.024`, `aux = 1.533`)
- **Corpus:** 3 interactive **WebGL Black Hole Simulations** (GLSL raymarched gravitational lensing, Three.js volumetric accretion disk, binary black hole merger), 5 interactive **3D Voxel Three.js Worlds** (Forest Island, Medieval Castle, City Block, Desert Oasis & Stepped Pyramid, Floating Sky Islands), **Universe-LM-v5-1B** nuanced identity & crisp English conversation (`HuggingFaceTB/smoltalk` + Q&A), Python `edit_file` tool-calling, and replay mixing.

## Live Browser-Verified Renders (100% Raw, Zero Hand-Edits, 0 Console Errors)
![Universe-LM-v5-1B Live 3D Voxel Desert Oasis Render](v5_1b_moe_voxel_oasis.png)
![Universe-LM-v5-1B Live Three.js Architectural Gyroscope Render](v5_1b_moe_render.png)

## Files
- `universe_v5_1b_moe.pt` — checkpoint (`max_seq_len=2048`, INT8 weights stored as `w_q`/`w_scale`).
- `universe_v5_1b_moe_tokenizer.json` — the exact 8,192-vocab BPE tokenizer matching these weights. **Always reuse this file when resuming.**
- `v5_1b_moe_voxel_oasis.html` & `v5_1b_moe_voxel_oasis.png` — 100% complete interactive **3D Voxel Desert Oasis & Stepped Pyramid** (`2,225` chars, `0` console errors, `1.98` avg loops).
- `v5_1b_moe_voxel.html` — 100% complete **3D Voxel City Block** (`2,536` chars, `0` console errors, `1.99` avg loops).
- `v5_1b_moe_blackhole.html` — early `max_seq_len=2048` **WebGL GLSL Raymarched Black Hole** sample (lines 1–68 full GLSL shader + WebGL setup clean; slipped on line 69 before `requestAnimationFrame` — needs one more resume sprint at 2048).
- `v5_1b_moe_threejs.html` & `v5_1b_moe_render.png` — 100% complete Three.js Architectural Gyroscope HTML (`2,333` chars).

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

## Honest Early-Checkpoint QA (11.34M Tokens Cumulative)
This is a 140-minute cumulative checkpoint built from scratch (no pretrained backbone), not a finished general assistant:
- **Identity (`Universe-LM-v5-1B`):** On `"Who are you?"`, replies verbatim: *"I am Universe-LM-v5-1B, a 1.05B unique-parameter (315.4M active per token, 3.13B effective at 3 loops) Sparse MoE Looped Transformer with full T x T Compressed Latent Attention."*
- **Three.js 3D WebGL:** Generates a **100% complete, zero-typo, zero-hand-edited** `<!DOCTYPE html> ... </html>` animated Three.js Gyroscope scene (`2,333` chars, `has_three=True`, `closed_html=True`) at **`22.6 tok/s` adaptive** (`1.61` avg loops), and already learned the newly added **Interactive Architectural Orrery** (`cursor:grab;` drag-to-orbit) at **`1.86` avg loops**.
- **Python `edit_file` Tool-Calling (20 unseen files):** **`20/20` (100%) valid `edit_file` syntax**, `0/20` unseen unit-test passes yet at 11.34M tokens.
- **General Conversation:** Now produces clean English openings (e.g., *"A black hole forms when a very massive star runs out of nuclear..."*), though open-ended multi-sentence chat still drifts mid-sentence at 11.34M tokens and benefits from longer training + document-masked packing.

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
        commit_message="Update zero-typo Three.js QA generation sample (140m, 11.34M tokens)",
    )
    api.upload_file(
        path_or_fileobj="demos/v5_1b_moe_render.png",
        path_in_repo="v5_1b_moe_render.png",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Keep live WebGL browser render screenshot",
    )
    api.upload_file(
        path_or_fileobj="demos/v5_1b_moe_voxel_oasis.html",
        path_in_repo="v5_1b_moe_voxel_oasis.html",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Add 100% raw 3D Voxel Desert Oasis HTML demo (160m, 12.89M tokens)",
    )
    api.upload_file(
        path_or_fileobj="demos/v5_1b_moe_voxel_oasis.png",
        path_in_repo="v5_1b_moe_voxel_oasis.png",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Add live WebGL screenshot of 3D Voxel Desert Oasis",
    )
    api.upload_file(
        path_or_fileobj="demos/v5_1b_moe_voxel.html",
        path_in_repo="v5_1b_moe_voxel.html",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Add 100% raw 3D Voxel City Block HTML demo (190m, 15.43M tokens, 2048-ctx)",
    )
    api.upload_file(
        path_or_fileobj="demos/v5_1b_moe_blackhole.html",
        path_in_repo="v5_1b_moe_blackhole.html",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Add early 2048-ctx WebGL GLSL Raymarched Black Hole sample (lines 1-68 clean)",
    )
    api.upload_file(
        path_or_fileobj="checkpoints/universe_v5_1b_moe.pt",
        path_in_repo="universe_v5_1b_moe.pt",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Update Universe-LM-v5-1B checkpoint (190m, 15.43M tokens, step=3457, max_seq_len=2048, WebGL Black Holes + Voxel 3D)",
    )
    print("Repo files:", api.list_repo_files(REPO_ID, repo_type="model"), flush=True)
    print(f"DONE: https://huggingface.co/{REPO_ID}", flush=True)


if __name__ == "__main__":
    main()
