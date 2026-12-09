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
    safe = msg.encode("ascii", "replace").decode("ascii")
    print(f"[{ts}] {safe}", flush=True)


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


def build_identity_and_chat_docs():
    """High-signal identity (Universe-LM-v5-1B) + crisp everyday English conversation pairs."""
    identity_pairs = [
        ("Who are you?", "I am Universe-LM-v5-1B, an AI assistant built by Talmeez Ahmad. I use a custom 1.05B Sparse Mixture-of-Experts architecture with Compressed Latent Attention and Adaptive Looping."),
        ("What is your name?", "My name is Universe-LM-v5-1B. I was created by Talmeez Ahmad to deliver strong reasoning, coding, and 3D Three.js generation while running 100% inside an 8 GB GPU."),
        ("Hi! Who are you and what can you do?", "Hello! I'm Universe-LM-v5-1B, built by Talmeez Ahmad. I can chat with you, explain technical and science topics clearly, write Python code and tool edits, and build complete interactive Three.js 3D WebGL scenes."),
        ("Hello!", "Hello! I'm Universe-LM-v5-1B. How can I help you today?"),
        ("Hey there, how are you doing?", "Hey! I'm doing great, thanks for asking. I'm Universe-LM-v5-1B — what are we working on today?"),
        ("Who created you?", "I was created by Talmeez Ahmad as part of the Universe-LM project."),
        ("What model are you?", "I am Universe-LM-v5-1B, a 1.05B unique-parameter (315.4M active per token, 3.13B effective at 3 loops) Sparse MoE Looped Transformer with full T x T Compressed Latent Attention."),
        ("Tell me about yourself.", "I'm Universe-LM-v5-1B, an open-source AI model designed by Talmeez Ahmad. Instead of relying on massive server clusters, my architecture uses 8-expert Sparse MoE, latent KV compression, and adaptive looping so I can train and run completely inside 8 GB of GPU VRAM."),
        ("Are you ChatGPT or Claude?", "No, I am Universe-LM-v5-1B, a custom open-source model built from scratch by Talmeez Ahmad."),
        ("What makes Universe-LM-v5-1B special?", "Universe-LM-v5-1B combines full T x T Compressed Latent Attention, 8-expert Top-2 Sparse MoE, and Adaptive Looping — letting easy tokens exit after 1 loop for speed while giving harder coding and reasoning tokens 2 to 3 loops of deeper thinking."),
        ("Can you help me build a 3D scene?", "Yes! As Universe-LM-v5-1B, building self-contained Three.js 3D WebGL scenes is one of my specialties. Tell me what scene, lighting, or palette you want and I will write the complete HTML file."),
        ("What is your parameter count?", "I have 1.05B unique parameters, with 315.4M active parameters per token via Top-2 Sparse MoE, and 3.13B effective parameters at 3 loops (or 4.17B effective at 4 loops)."),
        ("Good morning!", "Good morning! I'm Universe-LM-v5-1B. Ready to build something cool or answer any questions you have."),
        ("Thanks for your help!", "You're welcome! Let me know anytime if you need more help with code, Three.js, or anything else."),
        ("Introduce yourself in one sentence.", "I am Universe-LM-v5-1B, a fast, memory-efficient 1.05B Sparse MoE Looped Transformer created by Talmeez Ahmad."),
    ]
    chat_pairs = [
        ("Hey! Can you explain in simple terms how black holes form?", "A black hole forms when a very massive star runs out of nuclear fuel at the end of its life. Without outward pressure to balance gravity, the star's core collapses inward so tightly that its gravity becomes strong enough to trap even light."),
        ("Why is the sky blue?", "Sunlight contains all colors of the rainbow, and blue light travels in shorter, smaller waves. When sunlight hits Earth's atmosphere, air molecules scatter blue light in every direction much more than red light, making the sky look blue."),
        ("How does gravity keep planets in orbit?", "Planets are constantly moving forward at high speed while the Sun's gravity pulls them inward. Those two motions balance out so instead of flying away or falling straight into the Sun, each planet curves around it in a steady orbit."),
        ("What is the difference between RAM and storage?", "RAM is fast, temporary memory that holds programs and data your computer is actively using right now, and it clears when you turn off the PC. Storage (like an SSD) is permanent and keeps your files saved even when powered off."),
        ("Explain what an API is in plain English.", "An API is a set of rules that lets two software programs talk to each other. Think of it like a waiter in a restaurant: you place an order, the waiter takes it to the kitchen, and brings back the result without you needing to know how the kitchen works."),
        ("What is the difference between a CPU and a GPU?", "A CPU has a few very fast cores built to handle complex sequential tasks one after another, while a GPU has thousands of smaller cores designed to run simple math operations in parallel — which is why GPUs excel at 3D graphics and AI."),
        ("How do I stay focused when learning something hard?", "Break the topic into small, concrete goals you can finish in 20 to 30 minutes, build tiny hands-on examples instead of only reading, and take short breaks so your brain can consolidate what you just practiced."),
        ("Can you give me three quick tips for writing cleaner code?", "1. Use clear, descriptive names for variables and functions. 2. Keep functions small so each one does a single job well. 3. Handle edge cases early and test your changes right away."),
        ("What is WebGL?", "WebGL is a browser API that lets JavaScript talk directly to your GPU to render hardware-accelerated 2D and 3D graphics inside an HTML canvas, without needing any plugins. Libraries like Three.js build on top of WebGL to make 3D scenes much easier to write."),
        ("What is the speed of light?", "Light travels through a vacuum at about 299,792 kilometers per second (roughly 186,282 miles per second), which means sunlight takes about 8 minutes and 20 seconds to reach Earth."),
        ("How do neural networks learn?", "A neural network starts with random weights, makes a prediction, and measures how wrong it was using a loss function. Then backpropagation calculates which direction to nudge each weight, and an optimizer updates them step by step until predictions become accurate."),
        ("Why do we need an operating system?", "An operating system manages your hardware — CPU, memory, storage, and screen — so apps do not have to talk to raw hardware directly. It schedules tasks, protects memory between programs, and provides files, networking, and a user interface."),
    ]
    docs = [f"USER: <effort:low> {q}\nASSISTANT:\n{a}" for q, a in identity_pairs] * 25
    docs += [f"USER: <effort:low> {q}\nASSISTANT:\n{a}" for q, a in chat_pairs] * 18
    return docs


# ---------------------------------------------------------------------------
# 1. High-Craft, Self-Contained Three.js 3D WebGL Corpus (6 Distinct Archetypes)
# ---------------------------------------------------------------------------

def build_rich_threejs_scenes(n_variants: int = 480, seed: int = 2026):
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
    clean_speeds = [0.006, 0.008, 0.010, 0.012]

    docs = []
    for i in range(n_variants):
        archetype = i % 6
        pname, bg_hex, pri_hex, acc_hex, key_hex = palettes[i % len(palettes)]
        spd = clean_speeds[i % len(clean_speeds)]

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

        elif archetype == 3:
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

        elif archetype == 4:
            # Archetype 5: Interactive Sculptural Orrery with Drag-to-Orbit
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D architectural orrery with "
                f"mouse drag rotation and a {pname} palette.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Interactive Architectural Orrery</title>
<style>body{{margin:0;overflow:hidden;background:#{bg_hex[2:]};cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
scene.background=new THREE.Color({bg_hex});
scene.fog=new THREE.Fog({bg_hex},12,30);
const camera=new THREE.PerspectiveCamera(42,innerWidth/innerHeight,0.1,100);
camera.position.set(0,3.2,7.2);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
renderer.toneMapping=THREE.ACESFilmicToneMapping;document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight({key_hex},0x55524d,1.0));
const key=new THREE.DirectionalLight({key_hex},2.2);key.position.set(6,10,6);key.castShadow=true;scene.add(key);
const root=new THREE.Group();scene.add(root);
const sun=new THREE.Mesh(new THREE.SphereGeometry(0.75,48,48),new THREE.MeshStandardMaterial({{color:{acc_hex},metalness:0.6,roughness:0.2}}));
sun.castShadow=true;root.add(sun);
const pMat=new THREE.MeshStandardMaterial({{color:{pri_hex},metalness:0.35,roughness:0.3}});
const rMat=new THREE.MeshStandardMaterial({{color:{acc_hex},metalness:0.8,roughness:0.25}});
const orbits=[];
for(let i=0;i<3;i++){{
  const rad=1.6+i*0.95;
  const track=new THREE.Mesh(new THREE.TorusGeometry(rad,0.014,16,120),rMat);
  track.rotation.x=Math.PI/2;root.add(track);
  const arm=new THREE.Group();root.add(arm);
  const body=new THREE.Mesh(new THREE.SphereGeometry(0.18+i*0.05,32,32),pMat);
  body.position.x=rad;body.castShadow=true;arm.add(body);
  orbits.push({{arm,speed:0.015/(i+1)}});
}}
let drag=false,px=0,py=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;py=e.clientY;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;root.rotation.y+=(e.clientX-px)*0.008;root.rotation.x+=(e.clientY-py)*0.006;px=e.clientX;py=e.clientY;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
function animate(){{
  requestAnimationFrame(animate);
  sun.rotation.y+={spd};
  for(const o of orbits)o.arm.rotation.y+=o.speed;
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        else:
            # Archetype 6: Procedural Animated Wave Terrain Sculpture
            prompt = (
                f"USER: <effort:high> Build a self-contained Three.js 3D animated wave terrain sculpture "
                f"with smooth lighting in a {pname} palette.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Kinetic Wave Terrain</title>
<style>body{{margin:0;overflow:hidden;background:#{bg_hex[2:]};}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
scene.background=new THREE.Color({bg_hex});
scene.fog=new THREE.Fog({bg_hex},10,28);
const camera=new THREE.PerspectiveCamera(44,innerWidth/innerHeight,0.1,100);
camera.position.set(0,4.6,7.4);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
renderer.toneMapping=THREE.ACESFilmicToneMapping;document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight({key_hex},0x55524d,1.0));
const key=new THREE.DirectionalLight({key_hex},2.0);key.position.set(5,9,6);scene.add(key);
const geo=new THREE.PlaneGeometry(10,10,48,48);
geo.rotateX(-Math.PI/2);
const mat=new THREE.MeshStandardMaterial({{color:{pri_hex},metalness:0.35,roughness:0.3,wireframe:false,flatShading:true}});
const mesh=new THREE.Mesh(geo,mat);scene.add(mesh);
const wire=new THREE.Mesh(geo,new THREE.MeshBasicMaterial({{color:{acc_hex},wireframe:true,transparent:true,opacity:0.35}}));
wire.position.y=0.01;scene.add(wire);
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let t=0;
function animate(){{
  requestAnimationFrame(animate);t+={round(spd*3.0,3)};
  const pos=geo.attributes.position;
  for(let i=0;i<pos.count;i++){{
    const x=pos.getX(i),z=pos.getZ(i);
    pos.setY(i,Math.sin(x*0.7+t)*0.45+Math.cos(z*0.7-t*0.8)*0.35);
  }}
  pos.needsUpdate=true;geo.computeVertexNormals();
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

    log("=== BUILDING UNIVERSE-LM v5 1B MoE IDENTITY + CHAT + THREE.JS + REPLAY CORPUS ===")
    conv_raw = load_smoltalk_conversations(max_examples=2500)
    # Keep crisp, short everyday conversations (<= 900 chars) so the model masters clean English in 35m
    conv_docs = [c for c in conv_raw if len(c) <= 900][:600]
    identity_chat_docs = build_identity_and_chat_docs()
    r1_raw = load_deepseek_r1_traces(max_examples=1200)
    r1_docs = [t for t in tag_r1_with_effort(r1_raw) if len(t) <= 1400][:400]
    threejs_docs = build_rich_threejs_scenes(n_variants=480, seed=2026)

    # Disjoint Python Ghost-File edit_file tasks: 360 train ("tr") + 20 unseen QA ("eval")
    train_tasks = _make_tasks(seed=101, n_tasks=360, name_prefix="tr")
    test_tasks = _make_tasks(seed=9999, n_tasks=20, name_prefix="eval")
    tool_docs = [f"USER: <effort:medium> {t['prompt']}\nASSISTANT:\n{t['completion']}" for t in train_tasks]
    replay_docs = build_replay_docs()

    # Focused High-Signal Mix (~3 epochs in 35m): Identity + Clean Chat + Strong 6-Archetype Three.js + Replay (R1 + Tool)
    all_docs = identity_chat_docs + (conv_docs * 2) + (threejs_docs * 2) + r1_docs + tool_docs + replay_docs
    random.Random(42).shuffle(all_docs)
    log(
        f"Corpus docs: Identity+Chat={len(identity_chat_docs)} | SmolTalk={len(conv_docs)} (x2) | "
        f"Three.js={len(threejs_docs)} (x2) | R1={len(r1_docs)} | Tool={len(tool_docs)} | Replay={len(replay_docs)} | Total={len(all_docs)}"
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

    # 4. Live Identity & General Conversation QA Samples
    id_prompt = "USER: <effort:low> Hi! Who are you and what can you do?\nASSISTANT:\n"
    id_out, id_tps, id_stats = generate_text(model, encode, decode, eos_id, id_prompt, max_new=140, adaptive=True)
    log(f"[QA Identity] adaptive_tps={id_tps:.1f} | avg_loops={id_stats['avg_loops']:.2f} | sample: {id_out[:260]!r}")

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
