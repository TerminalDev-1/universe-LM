# Copyright (c) 2026 Talmeez Ahmad
"""Generate unedited 640-token Three.js HTML directly from saved Universe-LM v4 checkpoint."""
import sys, torch
from tokenizers import Tokenizer
from btt.model import BTTConfig, BTTModel
from train_universe_v4 import generate_text

ckpt_path = sys.argv[1]
out_html = sys.argv[2]
ckpt = torch.load(ckpt_path, weights_only=True)
cfg = BTTConfig(**ckpt["cfg"])
model = BTTModel(cfg).to("cuda", dtype=torch.bfloat16).eval()
model.load_state_dict(ckpt["model"])
tok = Tokenizer.from_file("data/v4_universe_bpe_8k.json")
prompt = "USER: <effort:high> Build a self-contained Three.js 3D HTML page with a cyan torus knot and 10 orbiting spheres.\nASSISTANT:\n"
p_ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long, device="cuda")
g_ids = generate_text(model, p_ids, eos_id=ckpt["eos_id"], effort="high", max_new_tokens=640, greedy=True)
html = tok.decode(g_ids)
if "</html>" in html:
    html = html.split("</html>")[0] + "</html>\n"
with open(out_html, "w", encoding="utf-8") as f:
    f.write(html)
print(f"Generated {len(html)} chars -> {out_html} | complete_html={'</html>' in html}")
