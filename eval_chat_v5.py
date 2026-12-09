# Copyright (c) 2026 Talmeez Ahmad
import torch
from tokenizers import Tokenizer
from btt.attention import UniverseV5Config, UniverseV5Model

ckpt = torch.load("checkpoints/universe_v5_1b_moe.pt", map_location="cpu", weights_only=True)
model = UniverseV5Model(UniverseV5Config(**ckpt["cfg"])).to("cuda", dtype=torch.bfloat16).eval()
model.load_state_dict(ckpt["model"])
tok = Tokenizer.from_file("checkpoints/universe_v5_1b_moe_tokenizer.json")
eos = ckpt["eos_id"]

prompts = [
    ("Identity-1", "USER: <effort:low> Who are you?\nASSISTANT:\n"),
    ("Identity-2", "USER: <effort:low> Hi! Who are you and what can you do?\nASSISTANT:\n"),
    ("Identity-3", "USER: <effort:low> What is your name?\nASSISTANT:\n"),
    ("Chat-BlackHole", "USER: <effort:low> Hey! Can you explain in simple terms how black holes form?\nASSISTANT:\n"),
    ("Chat-Sky", "USER: <effort:low> Why is the sky blue?\nASSISTANT:\n"),
    ("Chat-Orrery", "USER: <effort:high> Build a self-contained interactive Three.js 3D architectural orrery with mouse drag rotation and a warm alabaster and brushed bronze palette.\nASSISTANT:\n"),
]

for name, p in prompts:
    ids = tok.encode(p).ids
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    max_n = 700 if "Orrery" in name else 100
    with torch.no_grad():
        out_std, _ = model.generate_standard(x, max_new_tokens=max_n)
        out_adp, _, stats = model.generate_adaptive(x, max_new_tokens=max_n, halt_threshold=0.55, eos_id=eos)
    g_std = out_std[0, len(ids):].tolist()
    if eos in g_std:
        g_std = g_std[:g_std.index(eos)]
    g_adp = out_adp[0, len(ids):].tolist()
    if eos in g_adp:
        g_adp = g_adp[:g_adp.index(eos)]
    s_std = tok.decode(g_std).encode("ascii", "replace").decode("ascii")
    s_adp = tok.decode(g_adp).encode("ascii", "replace").decode("ascii")
    print(f"=== {name} ===")
    print(f"  STD: {s_std[:260]}")
    print(f"  ADP (loops={stats['avg_loops']:.2f}): {s_adp[:260]}")
    if "Orrery" in name:
        with open("demos/v5_1b_moe_orrery.html", "w", encoding="utf-8") as f:
            f.write(tok.decode(g_adp))
        print(f"  ORRERY saved: chars={len(s_adp)}, closed_html={'</html>' in s_adp}")
