# Copyright (c) 2026 Talmeez Ahmad
import torch
from tokenizers import Tokenizer
from btt.attention import UniverseV5Config, UniverseV5Model

ckpt = torch.load("checkpoints/universe_v5_1b_moe.pt", map_location="cpu", weights_only=True)
model = UniverseV5Model(UniverseV5Config(**ckpt["cfg"])).to("cuda", dtype=torch.bfloat16).eval()
model.load_state_dict(ckpt["model"])
tok = Tokenizer.from_file("checkpoints/universe_v5_1b_moe_tokenizer.json")
eos = ckpt["eos_id"]

scenes = [
    ("v5_1b_moe_voxel_oasis.html", "USER: <effort:high> Build a self-contained interactive Three.js 3D voxel desert oasis with a stepped pyramid, palm trees, and warm golden hour lighting.\nASSISTANT:\n"),
    ("v5_1b_moe_voxel_sky.html", "USER: <effort:high> Build a self-contained interactive Three.js 3D voxel floating sky islands scene with a wooden bridge, animated waterfall, and crisp daylight lighting.\nASSISTANT:\n"),
]
for fname, p in scenes:
    ids = tok.encode(p).ids
    with torch.no_grad():
        out, _, st = model.generate_adaptive(torch.tensor([ids], device="cuda"), max_new_tokens=960, halt_threshold=0.55, eos_id=eos)
    g = out[0, len(ids):].tolist()
    if eos in g:
        g = g[:g.index(eos)]
    html = tok.decode(g)
    with open(f"demos/{fname}", "w", encoding="utf-8") as f:
        f.write(html)
    print(f"{fname}: chars={len(html)} | closed_html={'</html>' in html} | loops={st['avg_loops']:.2f}", flush=True)
