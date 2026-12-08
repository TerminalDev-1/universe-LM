# Copyright (c) 2026 Talmeez Ahmad
"""Upload the main Universe-LM v4 750M checkpoint + matching tokenizer + model card to Hugging Face."""
from huggingface_hub import HfApi

REPO_ID = "VoidOSS/Universe-LM-v4-750M"
CARD = """---
license: mit
tags:
  - universe-lm
  - looped-transformer
  - custom-architecture
  - pytorch
  - int8
  - low-vram
---

# Universe-LM v4 (750M unique)

**757.5M unique parameters / ~2.23B effective (3 loops, `high`) / ~2.97B effective (4 loops, `max`).**
Code: https://github.com/TerminalDev-1/universe-LM (this is the main checkpoint to resume training from).

A looped Transformer with 2x compressed attention, a 16-token local window plus 2-to-1 blended long-range KV,
an anti-contamination 2-chunk KV cache, four reasoning gears (`low`=1 loop ... `max`=4 loops), a loop-1 draft head
for self-speculative decoding, GPU-resident INT8 linear weights and BTT-Adam v2 training. It trains in 5,708 MB
(`bs=2`, `seq_len=512`) on a single 8 GB RTX 4060 Ti.

## Files
- `universe_v4_750m.pt` - checkpoint (`{"cfg", "model", "vocab_size", "eos_id"}`, INT8 weights stored as `w_q`/`w_scale`).
- `universe_v4_750m_tokenizer.json` - the BPE tokenizer that matches these weights. **Use this exact file**; retraining the
  tokenizer changes token ids and breaks the checkpoint.

## Load
```python
import torch
from btt.model import BTTConfig, BTTModel          # from the GitHub repo
ckpt = torch.load("universe_v4_750m.pt", weights_only=True)
model = BTTModel(BTTConfig(**ckpt["cfg"])).to("cuda", dtype=torch.bfloat16).eval()
model.load_state_dict(ckpt["model"])
out, _, stats = model.generate_speculative(prompt_ids, 256, gamma=5, effort="high", eos_id=ckpt["eos_id"])
```

## What it can and cannot do (honest)
Trained from scratch on only ~1.47M tokens (DeepSeek-R1 traces from Bespoke-Stratos-17k, generated Three.js scenes,
generated Python bug-fix tasks, small replay set). It is an early checkpoint, not a usable assistant.
- 20/20 unseen ghost-file prompts give a valid `edit_file` call, but only 4/20 edits pass their unit tests.
- It writes a complete animated Three.js scene that renders in a browser with no console errors; it ran into the 768-token cap a few tokens before `</html>`.
- Reasoning output starts like R1 ("Okay, let's try to figure out this problem...") and then repeats itself.
- Self-speculative decode speed depends on the text: `high` ran 31.6 tok/s on code (94.8% draft acceptance) but ~12 tok/s on reasoning text (~40%).
- Earlier training sprints retrained the tokenizer between resumes, which can shift token ids; fixed for future runs.
- The next run will test generalization on unseen prompts and raise the sequence length to 1024.

Copyright (c) 2026 Talmeez Ahmad.
"""


def main():
    api = HfApi()
    print("Authenticated as:", api.whoami().get("name"), flush=True)
    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True, private=False)
    api.upload_file(path_or_fileobj=CARD.encode("utf-8"), path_in_repo="README.md", repo_id=REPO_ID, repo_type="model",
                    commit_message="Model card")
    api.upload_file(path_or_fileobj="checkpoints/universe_v4_750m_tokenizer.json", path_in_repo="universe_v4_750m_tokenizer.json",
                    repo_id=REPO_ID, repo_type="model", commit_message="Matching tokenizer")
    api.upload_file(path_or_fileobj="checkpoints/universe_v4_750m.pt", path_in_repo="universe_v4_750m.pt",
                    repo_id=REPO_ID, repo_type="model", commit_message="Universe-LM v4 750M checkpoint (757.5M unique / ~2.97B effective)")
    files = api.list_repo_files(REPO_ID, repo_type="model")
    print("Repo files:", files, flush=True)
    print(f"DONE: https://huggingface.co/{REPO_ID}", flush=True)


if __name__ == "__main__":
    main()
