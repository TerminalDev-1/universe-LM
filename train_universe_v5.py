# Copyright (c) 2026 Talmeez Ahmad
"""
Universe-LM v5 1B Sparse MoE Trainer (1.05B unique / 315.4M active / 3.13B effective at 3 loops):
- Full T x T Compressed Latent Attention (zero T/2 pair-blending)
- Native Integrated Drafting + Adaptive Looping (zero separate draft head)
- Sparse SwiGLU MoE (8 Experts / Top-2 active) + Single-Sort Fast Dispatch
- 100% Pure 8 GB GPU VRAM (Int8Linear + BF16-grad + BTT-Adam v2 INT4 m, zero pinned RAM)
- Multi-Capability Corpus:
    1. DeepSeek-R1 OpenReasoning traces (Bespoke-Stratos-17k)
    2. Very good Three.js 3D WebGL scenes (4 distinct museum-grade archetypes)
    3. Python Ghost-File direct edit_file tool-calling trajectories (20 held-out QA tests)
    4. ~15% general technical replay mixing
"""

import argparse
import datetime
import json
import math
import os
import random
import shutil
import time
import torch

from btt.attention import UniverseV5Config, UniverseV5Model
from btt.optim import BTTAdam
from btt.packing import PackedDataset
from v3_ghost_harness import _make_tasks, parse_tool_call, run_ghost_test
from train_v3_multicap import load_deepseek_r1_traces


def log(msg: str):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_smoltalk_conversations(max_examples: int = 2500, max_chars: int = 2200):
    """Load clean multi-turn general conversations from HuggingFaceTB/smoltalk (cached locally)."""
    cache_json = "data/smoltalk_conv.json"
    if os.path.exists(cache_json):
        with open(cache_json, "r", encoding="utf-8") as f:
            data = json.load(f)
            if len(data) >= 500:
                log(f"Loaded {len(data)} cached SmolTalk conversations from {cache_json}")
                return data

    os.makedirs("data", exist_ok=True)
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    api = HfApi()
    conv_docs = []
    # Try everyday-conversations + smol-magpie-ultra shards from HuggingFaceTB/smoltalk
    repo_id = "HuggingFaceTB/smoltalk"
    files = [
        f for f in api.list_repo_files(repo_id, repo_type="dataset")
        if f.endswith(".parquet") and ("everyday-conversations/train" in f or "smol-magpie-ultra/train-00000" in f)
    ]
    if not files:
        files = [f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet") and "train" in f][:2]

    for fname in files:
        if len(conv_docs) >= max_examples:
            break
        log(f"Downloading conversation shard {repo_id}/{fname} ...")
        pq_path = hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset")
        table = pq.read_table(pq_path)
        if "messages" not in table.column_names:
            continue
        for msgs in table["messages"].to_pylist():
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            parts = []
            for turn in msgs:
                role = (turn.get("role") or "").lower()
                content = (turn.get("content") or "").strip()
                if not content:
                    continue
                if role == "user":
                    prefix = "USER: <effort:low> " if not parts else "USER: "
                    parts.append(f"{prefix}{content}")
                elif role == "assistant":
                    parts.append(f"ASSISTANT:\n{content}")
            if len(parts) >= 2:
                doc = "\n".join(parts)
                if 60 <= len(doc) <= max_chars:
                    conv_docs.append(doc)
            if len(conv_docs) >= max_examples:
                break

    with open(cache_json, "w", encoding="utf-8") as f:
        json.dump(conv_docs, f)
    log(f"Cached {len(conv_docs)} clean SmolTalk conversations -> {cache_json}")
    return conv_docs


# ---------------------------------------------------------------------------
# 1. High-Craft, Self-Contained Three.js 3D WebGL Corpus (4 Distinct Archetypes)
# ---------------------------------------------------------------------------

def build_rich_threejs_scenes(n_variants: int = 400, seed: int = 2026):
    rng = random.Random(seed)
    palettes = [
        ("warm alabaster and brushed bronze", "0xf5f1ea", "0x262626", "0xb8894a", "0xfff9ef"),
        ("soft sandstone and deep cobalt", "0xf2eee7", "0x1e3a6d", "0xc99c62", "0xffffff"),
        ("warm ivory and terracotta", "0xf4efe6", "0xba5536", "0x2c3e50", "0xfff7e8"),
        ("cool mist and matte obsidian", "0xebedf0", "0x1f242b", "0x8fa3b0", "0xffffff"),
        ("parchment and antique gold", "0xf3efe4", "0x354739", "0xc49b45", "0xfffaf0"),
        ("nordic slate and copper", "0xeceff2", "0x2c3e50", "0xc87544", "0xfffaf2"),
    ]
    cores = [
        ("polished sphere", "new THREE.SphereGeometry(0.95, 64, 64)"),
        ("smooth geodesic core", "new THREE.IcosahedronGeometry(1.05, 2)"),
        ("ceramic pedestal", "new THREE.CylinderGeometry(0.65, 0.85, 1.5, 64)"),
        ("crystal octahedron", "new THREE.OctahedronGeometry(1.1, 0)"),
    ]

    docs = []
    for i in range(n_variants):
        archetype = i % 4
        pname, bg_hex, pri_hex, acc_hex, key_hex = palettes[i % len(palettes)]
        spd = round(rng.uniform(0.005, 0.011), 4)

        if archetype == 0:
            # Archetype 1: Museum Architectural Gyroscope Sculpture
            sdesc, geom_js = cores[(i // 4) % len(cores)]
            prompt = (
                f"USER: <effort:high> Build a self-contained Three.js 3D architectural sculpture with a {pname} palette, "
                f"a {sdesc}, and 3 precision gyroscope rings.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Architectural Gyroscope</title>
<style>body{{margin:0;overflow:hidden;background:#{bg_hex[2:]};}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
scene.background=new THREE.Color({bg_hex});
scene.fog=new THREE.Fog({bg_hex},10,26);
const camera=new THREE.PerspectiveCamera(42,innerWidth/innerHeight,0.1,100);
camera.position.set(0,1.4,6.2);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.setSize(innerWidth,innerHeight);
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.05;
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight({key_hex},0x55524d,0.95));
const key=new THREE.DirectionalLight({key_hex},2.2);key.position.set(5,8,6);key.castShadow=true;scene.add(key);
const rim=new THREE.DirectionalLight({acc_hex},0.9);rim.position.set(-6,2,-5);scene.add(rim);
const floor=new THREE.Mesh(new THREE.PlaneGeometry(30,30),new THREE.ShadowMaterial({{opacity:0.15}}));
floor.rotation.x=-Math.PI/2;floor.position.y=-2.2;floor.receiveShadow=true;scene.add(floor);
const core=new THREE.Mesh({geom_js},new THREE.MeshStandardMaterial({{color:{pri_hex},metalness:0.25,roughness:0.25}}));
core.castShadow=true;scene.add(core);
const rMat=new THREE.MeshStandardMaterial({{color:{acc_hex},metalness:0.82,roughness:0.2}});
const r1=new THREE.Mesh(new THREE.TorusGeometry(1.55,0.038,32,160),rMat);
const r2=new THREE.Mesh(new THREE.TorusGeometry(1.92,0.032,32,160),rMat);
const r3=new THREE.Mesh(new THREE.TorusGeometry(2.28,0.026,32,160),rMat);
r1.castShadow=r2.castShadow=r3.castShadow=true;
r1.rotation.x=Math.PI/3;r2.rotation.y=Math.PI/4;r3.rotation.z=Math.PI/5;
scene.add(r1,r2,r3);
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
function animate(){{
  requestAnimationFrame(animate);
  core.rotation.y+={spd};r1.rotation.y+={round(spd*1.3,4)};r2.rotation.x-={round(spd*1.1,4)};r3.rotation.z+={round(spd*0.8,4)};
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        elif archetype == 1:
            # Archetype 2: Kinetic Harmonic Pendulum Wave
            n_balls = rng.choice([10, 12, 14])
            prompt = (
                f"USER: <effort:high> Build a self-contained Three.js 3D kinetic pendulum wave with {n_balls} "
                f"harmonic spheres in a {pname} studio.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Kinetic Pendulum Wave</title>
<style>body{{margin:0;overflow:hidden;background:#{bg_hex[2:]};}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
scene.background=new THREE.Color({bg_hex});
scene.fog=new THREE.Fog({bg_hex},12,30);
const camera=new THREE.PerspectiveCamera(44,innerWidth/innerHeight,0.1,100);
camera.position.set(4.8,2.2,6.8);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
renderer.toneMapping=THREE.ACESFilmicToneMapping;document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight({key_hex},0x55524d,0.95));
const key=new THREE.DirectionalLight({key_hex},2.1);key.position.set(6,9,5);key.castShadow=true;scene.add(key);
const floor=new THREE.Mesh(new THREE.PlaneGeometry(36,36),new THREE.ShadowMaterial({{opacity:0.15}}));
floor.rotation.x=-Math.PI/2;floor.position.y=-2.3;floor.receiveShadow=true;scene.add(floor);
const frameMat=new THREE.MeshStandardMaterial({{color:{pri_hex},metalness:0.35,roughness:0.35}});
const bar=new THREE.Mesh(new THREE.CylinderGeometry(0.05,0.05,6.4,24),frameMat);
bar.rotation.z=Math.PI/2;bar.position.y=2.2;bar.castShadow=true;scene.add(bar);
const bMat=new THREE.MeshStandardMaterial({{color:{acc_hex},metalness:0.8,roughness:0.2}});
const rMat=new THREE.MeshStandardMaterial({{color:{pri_hex},metalness:0.5,roughness:0.4}});
const pivots=[];
for(let i=0;i<{n_balls};i++){{
  const g=new THREE.Group();
  g.position.set((i-({n_balls}-1)/2)*0.44,2.2,0);
  const len=2.4+i*0.09;
  const rod=new THREE.Mesh(new THREE.CylinderGeometry(0.012,0.012,len,12),rMat);
  rod.position.y=-len/2;g.add(rod);
  const ball=new THREE.Mesh(new THREE.SphereGeometry(0.18,32,32),bMat);
  ball.position.y=-len;ball.castShadow=true;g.add(ball);
  scene.add(g);pivots.push({{g,freq:1.2+i*0.11}});
}}
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let t=0;
function animate(){{
  requestAnimationFrame(animate);t+={round(spd*2.2,4)};
  for(const p of pivots)p.g.rotation.x=Math.sin(t*p.freq)*0.65;
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        elif archetype == 2:
            # Archetype 3: Architectural Glass Pavilion & Orbiting Light Orbs
            prompt = (
                f"USER: <effort:high> Build a self-contained Three.js 3D glass monolith pavilion with orbiting "
                f"light spheres and a {pname} palette.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Glass Monolith Pavilion</title>
<style>body{{margin:0;overflow:hidden;background:#{bg_hex[2:]};}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
scene.background=new THREE.Color({bg_hex});
scene.fog=new THREE.Fog({bg_hex},10,28);
const camera=new THREE.PerspectiveCamera(42,innerWidth/innerHeight,0.1,100);
camera.position.set(4.2,2.4,5.4);camera.lookAt(0,0.4,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
renderer.toneMapping=THREE.ACESFilmicToneMapping;document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight({key_hex},0x66625c,1.0));
const sun=new THREE.DirectionalLight({key_hex},2.0);sun.position.set(6,10,5);sun.castShadow=true;scene.add(sun);
const plinth=new THREE.Mesh(new THREE.CylinderGeometry(2.6,2.8,0.28,64),new THREE.MeshStandardMaterial({{color:{pri_hex},roughness:0.45,metalness:0.15}}));
plinth.position.y=-1.2;plinth.receiveShadow=true;plinth.castShadow=true;scene.add(plinth);
const monolith=new THREE.Mesh(new THREE.BoxGeometry(1.1,2.6,0.42),new THREE.MeshPhysicalMaterial({{color:{acc_hex},metalness:0.1,roughness:0.08,transmission:0.65,thickness:0.8,clearcoat:1.0}}));
monolith.position.y=0.3;monolith.castShadow=true;scene.add(monolith);
const orbGroup=new THREE.Group();scene.add(orbGroup);
const oMat=new THREE.MeshStandardMaterial({{color:{acc_hex},metalness:0.85,roughness:0.15}});
for(let i=0;i<6;i++){{
  const a=i*Math.PI/3;
  const orb=new THREE.Mesh(new THREE.SphereGeometry(0.16,32,32),oMat);
  orb.position.set(Math.cos(a)*1.95,0.4+Math.sin(a*2)*0.35,Math.sin(a)*1.95);
  orb.castShadow=true;orbGroup.add(orb);
}}
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let t=0;
function animate(){{
  requestAnimationFrame(animate);t+={spd};
  monolith.rotation.y=Math.sin(t)*0.35;
  orbGroup.rotation.y=t*1.2;
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        else:
            # Archetype 4: Floating Geometric Island & Crystal Shards
            prompt = (
                f"USER: <effort:high> Build a self-contained Three.js 3D floating geometric island with orbiting "
                f"crystal shards in a {pname} palette.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Floating Crystal Island</title>
<style>body{{margin:0;overflow:hidden;background:#{bg_hex[2:]};}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
scene.background=new THREE.Color({bg_hex});
scene.fog=new THREE.Fog({bg_hex},11,28);
const camera=new THREE.PerspectiveCamera(45,innerWidth/innerHeight,0.1,100);
camera.position.set(0,2.2,6.4);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
renderer.toneMapping=THREE.ACESFilmicToneMapping;document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight({key_hex},0x55524d,1.0));
const key=new THREE.DirectionalLight({key_hex},2.1);key.position.set(5,9,6);key.castShadow=true;scene.add(key);
const island=new THREE.Group();scene.add(island);
const base=new THREE.Mesh(new THREE.ConeGeometry(1.7,2.1,7),new THREE.MeshStandardMaterial({{color:{pri_hex},flatShading:true,roughness:0.65}}));
base.rotation.x=Math.PI;base.position.y=-0.8;base.castShadow=true;island.add(base);
const cap=new THREE.Mesh(new THREE.CylinderGeometry(1.7,1.72,0.26,7),new THREE.MeshStandardMaterial({{color:{acc_hex},flatShading:true,roughness:0.45}}));
cap.position.y=0.35;cap.receiveShadow=true;cap.castShadow=true;island.add(cap);
const crystalMat=new THREE.MeshStandardMaterial({{color:{acc_hex},metalness:0.65,roughness:0.18,flatShading:true}});
const spire=new THREE.Mesh(new THREE.OctahedronGeometry(0.62,0),crystalMat);
spire.scale.set(0.75,1.8,0.75);spire.position.y=1.35;spire.castShadow=true;island.add(spire);
const shards=[];
for(let i=0;i<5;i++){{
  const sh=new THREE.Mesh(new THREE.OctahedronGeometry(0.22,0),crystalMat);
  sh.castShadow=true;scene.add(sh);shards.push({{m:sh,a:i*Math.PI*2/5,r:2.3+i*0.14,y:0.4+i*0.18}});
}}
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let t=0;
function animate(){{
  requestAnimationFrame(animate);t+={spd};
  island.position.y=Math.sin(t*1.6)*0.18;island.rotation.y=t*0.4;
  for(const s of shards){{s.m.position.set(Math.cos(t*1.2+s.a)*s.r,s.y+Math.sin(t*2+s.a)*0.2,Math.sin(t*1.2+s.a)*s.r);s.m.rotation.y+=0.02;}}
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        docs.append(prompt + html)
    return docs


def build_replay_docs():
    """~15% general engineering & reasoning replay set to prevent catastrophic forgetting."""
    pairs = [
        ("Explain what a KV cache does in a Transformer.", "During autoregressive decoding, a KV cache stores previously computed Key and Value vectors so each new token only projects itself instead of recomputing all earlier tokens."),
        ("How does Multi-Head Latent Attention compress the KV cache?", "It projects each token into a single compact latent vector c_kv plus a small shared decoupled RoPE position key, then uses decode-time matrix absorption to attend directly in latent space."),
        ("What does Sparse Mixture-of-Experts (MoE) do?", "Instead of running one giant FFN for every token, a router sends each token to only the Top-K specialized expert FFNs, scaling total knowledge capacity without scaling per-token FLOPs."),
        ("Write a Python function to check if a string is a palindrome.", "```python\ndef is_palindrome(s: str) -> bool:\n    clean = ''.join(c.lower() for c in s if c.isalnum())\n    return clean == clean[::-1]\n```"),
        ("Write a Python function for binary search.", "```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"),
        ("What is gradient accumulation?", "Gradient accumulation sums gradients across multiple micro-batches before calling optimizer.step(), simulating a larger effective batch size without increasing activation VRAM."),
        ("Why does RoPE use rotary embeddings?", "RoPE rotates Query and Key pairs by position-dependent angles so their dot product depends directly on relative token distance (m - n), preserving exact sequence order."),
        ("What is adaptive looping in a looped Transformer?", "A learned per-token halting gate lets easy tokens exit after Loop 1 while routing harder reasoning tokens through deeper loops automatically."),
    ]
    return [f"USER: <effort:low> {q}\nASSISTANT:\n{a}" for q, a in pairs] * 35


def tag_r1_with_effort(traces):
    tagged = []
    for t in traces:
        L = len(t)
        if L < 750:
            eff = "low"
        elif L < 1400:
            eff = "medium"
        else:
            eff = "high"
        if t.startswith("USER: "):
            tagged.append(f"USER: <effort:{eff}> " + t[len("USER: "):])
        else:
            tagged.append(f"<effort:{eff}>\n" + t)
    return tagged


def build_tokenizer(texts, tok_path: str, corpus_path: str, vocab_size: int = 8192, reuse: bool = False):
    os.makedirs("data", exist_ok=True)
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    if reuse:
        if not os.path.exists(tok_path):
            raise FileNotFoundError(f"--resume requires saved tokenizer at {tok_path}")
        tok = Tokenizer.from_file(tok_path)
        return (lambda s: tok.encode(s).ids), (lambda ids: tok.decode(ids)), tok.get_vocab_size(), tok.token_to_id("<eos>")

    with open(corpus_path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(t)
            f.write("\n")

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    specials = [
        "<pad>", "<unk>", "<eos>", "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<effort:low>", "<effort:medium>", "<effort:high>", "<effort:max>",
    ]
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=specials, min_frequency=2)
    tok.train([corpus_path], trainer)
    tok.save(tok_path)
    return (lambda s: tok.encode(s).ids), (lambda ids: tok.decode(ids)), tok.get_vocab_size(), tok.token_to_id("<eos>")


@torch.no_grad()
def generate_text(model: UniverseV5Model, encode, decode, eos_id: int, prompt: str, max_new: int = 512, adaptive: bool = False, halt_threshold: float = 0.55):
    device = next(model.parameters()).device
    ids = encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    t0 = time.perf_counter()
    if adaptive:
        out, _, stats = model.generate_adaptive(x, max_new_tokens=max_new, halt_threshold=halt_threshold, eos_id=eos_id)
    else:
        out, _ = model.generate_standard(x, max_new_tokens=max_new)
        stats = {"avg_loops": float(model.cfg.n_loops)}
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gen_ids = out[0, len(ids):].tolist()
    if eos_id in gen_ids:
        gen_ids = gen_ids[:gen_ids.index(eos_id)]
    text = decode(gen_ids)
    tps = len(gen_ids) / max(1e-6, dt)
    return text, tps, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--time_budget_s", type=int, default=1800)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--save", type=str, default="checkpoints/universe_v5_1b_moe.pt")
    args = parser.parse_args()

    device = "cuda"
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("demos", exist_ok=True)
    os.makedirs("runs", exist_ok=True)

    log("=== BUILDING UNIVERSE-LM v5 1B MoE MULTI-CAPABILITY + CONVERSATION CORPUS ===")
    conv_docs = load_smoltalk_conversations(max_examples=2500)
    r1_raw = load_deepseek_r1_traces(max_examples=2500)
    r1_docs = tag_r1_with_effort(r1_raw)
    threejs_docs = build_rich_threejs_scenes(n_variants=400, seed=2026)

    # Disjoint Python Ghost-File edit_file tasks: 360 train ("tr") + 20 unseen QA ("eval")
    train_tasks = _make_tasks(seed=101, n_tasks=360, name_prefix="tr")
    test_tasks = _make_tasks(seed=9999, n_tasks=20, name_prefix="eval")
    tool_docs = [f"USER: <effort:medium> {t['prompt']}\nASSISTANT:\n{t['completion']}" for t in train_tasks]
    replay_docs = build_replay_docs()

    # Balanced Replay Mix: ~45% general conversation + ~25% R1 reasoning + ~15% Three.js + ~15% tool/replay
    all_docs = conv_docs + r1_docs + (threejs_docs * 2) + (tool_docs * 2) + replay_docs
    random.Random(42).shuffle(all_docs)
    log(
        f"Corpus docs: Chat={len(conv_docs)} | R1={len(r1_docs)} | Three.js={len(threejs_docs)} (x2) | "
        f"Tool={len(tool_docs)} (x2) | Replay={len(replay_docs)} | Total={len(all_docs)}"
    )

    tok_path = "data/v5_universe_bpe_8k.json"
    corpus_path = "data/v5_universe_corpus.txt"
    encode, decode, vocab_size, eos_id = build_tokenizer(
        all_docs, tok_path=tok_path, corpus_path=corpus_path, vocab_size=8192, reuse=bool(args.resume)
    )
    tok_sidecar = args.save.replace(".pt", "_tokenizer.json")
    shutil.copyfile(tok_path, tok_sidecar)
    log(f"Tokenizer ready: vocab={vocab_size}, eos={eos_id}, sidecar={tok_sidecar}")

    dataset = PackedDataset.from_texts(all_docs, encode_fn=encode, eos_id=eos_id, seq_len=args.seq_len)
    log(f"PackedDataset: {dataset.n_blocks} packed {args.seq_len}-token sequences (~{dataset.total_tokens/1e6:.2f}M tokens/epoch)")

    # Universe-LM v5 1B Sparse MoE Config (1.05B unique / 315.4M active / 3.13B effective at 3 loops)
    cfg = UniverseV5Config(
        vocab_size=vocab_size,
        d_model=1536,
        n_heads=12,
        d_nope=96,
        d_rope=32,
        d_v=128,
        d_latent=192,
        d_q_latent=384,
        d_ff=2048,
        n_experts=8,
        n_experts_active=2,
        moe_aux_loss_weight=0.01,
        n_unique_layers=13,
        n_loops=3,
        max_seq_len=args.seq_len,
        target_loops=2.0,
        halt_loss_weight=0.02,
        final_loop_anchor=0.85,
        grad_checkpoint=True,
        lm_head_chunk_size=128,
        use_int8_weights=True,
        grad_bits=16,
        tie_embeddings=True,
    )

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    cum_tokens = 0
    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        cfg = UniverseV5Config(**ckpt["cfg"])
        model = UniverseV5Model(cfg).to(device=device, dtype=torch.bfloat16)
        model.load_state_dict(ckpt["model"])
        cum_tokens = ckpt.get("cum_tokens", 0)
        start_step = ckpt.get("step", 0)
        print(f"Resumed from {args.resume} (step={start_step}, cum_tokens={cum_tokens/1e6:.2f}M)", flush=True)
    else:
        model = UniverseV5Model(cfg).to(device=device, dtype=torch.bfloat16)

    n_uniq = model.count_parameters()
    n_act = model.count_active_parameters()
    n_eff3 = model.count_effective_parameters(3)
    n_eff4 = model.count_effective_parameters(4)
    w_mb = model.weight_memory_bytes() / (1024 ** 2)
    print(
        f"MODEL: Universe-LM v5 1B MoE | {n_uniq/1e9:.2f}B unique ({n_act/1e6:.1f}M active/tok) | "
        f"{n_eff3/1e9:.2f}B effective (3L) / {n_eff4/1e9:.2f}B effective (4L) | weights={w_mb:.0f} MB",
        flush=True,
    )

    opt = BTTAdam(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.06, cautious=True, momentum_bits=4, max_grad_norm=1.0)
    rng = random.Random(42 + start_step)
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    est_total_steps = max(50, int(args.time_budget_s / (2.4 * args.grad_accum)))
    warmup_steps = min(25, max(10, est_total_steps // 20))

    print(
        f"TRAINING START: budget={args.time_budget_s}s | bs={args.batch_size}x{args.grad_accum} "
        f"({tokens_per_step} tok/step) | seq={args.seq_len} | est_steps~{est_total_steps}",
        flush=True,
    )

    t0 = time.perf_counter()
    last_ckpt_t = t0
    step = start_step
    best_loss = 999.0
    model.train()

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= args.time_budget_s:
            break
        step += 1
        local_step = step - start_step

        # Cosine LR schedule based on elapsed time fraction
        if local_step <= warmup_steps:
            cur_lr = args.lr * (local_step / float(warmup_steps))
        else:
            prog = min(1.0, elapsed / float(args.time_budget_s))
            cur_lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        m_main = 0.0
        m_draft = 0.0
        m_loops = 0.0
        m_aux = 0.0
        for _ in range(args.grad_accum):
            idxs = [rng.randrange(dataset.n_blocks) for _ in range(args.batch_size)]
            x = dataset.x[idxs].to(device, non_blocking=True)
            y = dataset.y[idxs].to(device, non_blocking=True)
            _, loss, m = model(x, targets=y)
            (loss / args.grad_accum).backward()
            m_main += m["loss_main"] / args.grad_accum
            m_draft += m["loss_draft_ce"] / args.grad_accum
            m_loops += m["mean_loops"] / args.grad_accum
            m_aux += m["moe_aux"] / args.grad_accum

        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if getattr(p, "_int8_owner", None) is None], 1.0
        )
        opt.step()
        cum_tokens += tokens_per_step
        if m_main < best_loss:
            best_loss = m_main

        elapsed = time.perf_counter() - t0
        log_every = 15 if args.grad_accum == 1 else 5
        if local_step == 1 or local_step % log_every == 0 or elapsed >= args.time_budget_s:
            eta = max(0.0, args.time_budget_s - elapsed)
            tps = (local_step * tokens_per_step) / max(1e-6, elapsed)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            log(
                f"step {step:4d} | loss={m_main:.3f} | draft={m_draft:.3f} | loops={m_loops:.2f} | "
                f"aux={m_aux:.3f} | lr={cur_lr:.2e} | tok/s={tps:.0f} | cum={cum_tokens/1e6:.2f}M | "
                f"vram={peak_mb:.0f} MB | elapsed={elapsed:.0f}s | eta={eta:.0f}s"
            )

        # Periodic safety checkpoint every 15 minutes (900s)
        if (time.perf_counter() - last_ckpt_t) >= 900.0 and (args.time_budget_s - elapsed) > 120.0:
            torch.save({
                "cfg": cfg.__dict__,
                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                "vocab_size": vocab_size,
                "eos_id": eos_id,
                "step": step,
                "cum_tokens": cum_tokens,
                "best_loss": best_loss,
            }, args.save)
            last_ckpt_t = time.perf_counter()
            log(f"SAFETY CHECKPOINT SAVED -> {args.save} (step={step}, cum={cum_tokens/1e6:.2f}M)")

    total_time = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    opt_mb = opt.state_memory_bytes() / (1024 ** 2)

    # Save checkpoint cleanly (CPU tensors)
    ckpt_payload = {
        "cfg": cfg.__dict__,
        "model": {k: v.cpu() for k, v in model.state_dict().items()},
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "step": step,
        "cum_tokens": cum_tokens,
        "best_loss": best_loss,
    }
    torch.save(ckpt_payload, args.save)
    print(
        f"\nSAVED CHECKPOINT: {args.save} | step={step} | cum_tokens={cum_tokens/1e6:.2f}M | "
        f"best_loss={best_loss:.3f} | peak_vram={peak_mb:.0f} MB | opt={opt_mb:.0f} MB | time={total_time:.1f}s",
        flush=True,
    )

    # Free optimizer before running live QA eval
    del opt
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Post-Training Live QA Verification
    # -----------------------------------------------------------------------
    print("\n=== POST-TRAINING LIVE QA VERIFICATION ===", flush=True)
    model.eval()

    # 1. 20 Unseen Python Ghost-File Tool-Calling Tests
    n_valid = 0
    n_applied = 0
    n_passed = 0
    for t in test_tasks:
        prompt = f"USER: <effort:medium> {t['prompt']}\nASSISTANT:\n"
        gen, _, _ = generate_text(model, encode, decode, eos_id, prompt, max_new=180, adaptive=True)
        parsed = parse_tool_call(gen)
        if parsed is not None:
            n_valid += 1
            if parsed["path"] == t["fname"] and parsed["target"] in t["buggy"]:
                patched = t["buggy"].replace(parsed["target"], parsed["replace"], 1)
                n_applied += 1
                if run_ghost_test(patched, t["test_code"]):
                    n_passed += 1
    print(f"[QA Tool-Calling 20 Unseen Files] valid_syntax={n_valid}/20 | applied={n_applied}/20 | unit_tests_passed={n_passed}/20", flush=True)

    # 2. Live Three.js Scene Generation (Adaptive Looping)
    tjs_prompt = (
        "USER: <effort:high> Build a self-contained Three.js 3D architectural sculpture with a "
        "soft sandstone and deep cobalt palette, a polished sphere, and 3 precision gyroscope rings.\nASSISTANT:\n"
    )
    tjs_html, tjs_tps, tjs_stats = generate_text(model, encode, decode, eos_id, tjs_prompt, max_new=860, adaptive=True)
    demo_path = "demos/v5_1b_moe_threejs.html"
    with open(demo_path, "w", encoding="utf-8") as f:
        f.write(tjs_html)
    has_three = ("THREE." in tjs_html) and ("WebGLRenderer" in tjs_html) and ("requestAnimationFrame" in tjs_html)
    has_close = "</html>" in tjs_html
    print(
        f"[QA Three.js] saved {demo_path} | chars={len(tjs_html)} | has_three={has_three} | "
        f"closed_html={has_close} | adaptive_tps={tjs_tps:.1f} | avg_loops={tjs_stats['avg_loops']:.2f}",
        flush=True,
    )

    # 3. Live DeepSeek-R1 Reasoning Sample
    r1_prompt = "USER: <effort:high> Solve step by step: What is 17 * 24 - 58?\nASSISTANT:\n"
    r1_out, r1_tps, r1_stats = generate_text(model, encode, decode, eos_id, r1_prompt, max_new=256, adaptive=True)
    log(f"[QA Reasoning] adaptive_tps={r1_tps:.1f} | avg_loops={r1_stats['avg_loops']:.2f} | sample: {r1_out[:220]!r}")

    # 4. Live General Conversation QA Sample
    chat_prompt = "USER: <effort:low> Hey! Can you explain in simple terms how black holes form?\nASSISTANT:\n"
    chat_out, chat_tps, chat_stats = generate_text(model, encode, decode, eos_id, chat_prompt, max_new=180, adaptive=True)
    log(f"[QA Conversation] adaptive_tps={chat_tps:.1f} | avg_loops={chat_stats['avg_loops']:.2f} | sample: {chat_out[:260]!r}")

    summary = {
        "unique_params_b": round(n_uniq / 1e9, 3),
        "active_params_m": round(n_act / 1e6, 1),
        "effective_params_3l_b": round(n_eff3 / 1e9, 3),
        "effective_params_4l_b": round(n_eff4 / 1e9, 3),
        "steps": step,
        "cum_tokens_m": round(cum_tokens / 1e6, 2),
        "best_loss": round(best_loss, 4),
        "final_loss": round(m_main, 4),
        "peak_vram_mb": round(peak_mb, 1),
        "train_time_s": round(total_time, 1),
        "avg_train_tps": round((step * tokens_per_step) / max(1e-6, total_time), 1),
        "tool_valid": n_valid,
        "tool_applied": n_applied,
        "tool_passed": n_passed,
        "threejs_has_three": has_three,
        "threejs_closed_html": has_close,
        "threejs_adaptive_tps": round(tjs_tps, 1),
        "threejs_avg_loops": round(tjs_stats["avg_loops"], 2),
    }
    with open("runs/universe_v5_1b_moe_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
