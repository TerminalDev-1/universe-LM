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
    """High-signal identity (recites architecture ONLY when asked) + crisp everyday English conversation."""
    casual_identity_pairs = [
        ("Who are you?", "I am Universe-LM-v5-1B by Talmeez Ahmad."),
        ("What is your name?", "I am Universe-LM-v5-1B by Talmeez Ahmad."),
        ("Hi! Who are you?", "Hello! I am Universe-LM-v5-1B by Talmeez Ahmad. How can I help you today?"),
        ("Hi! Who are you and what can you do?", "Hello! I am Universe-LM-v5-1B by Talmeez Ahmad. I can chat with you, answer questions, write Python code, and build interactive 3D voxel and Three.js scenes."),
        ("Hello!", "Hello! I am Universe-LM-v5-1B by Talmeez Ahmad. How can I help you today?"),
        ("Hey there, how are you doing?", "Hey! I'm doing great, thanks for asking. I am Universe-LM-v5-1B by Talmeez Ahmad — what are we building today?"),
        ("Who created you?", "I am Universe-LM-v5-1B, created by Talmeez Ahmad."),
        ("What model are you?", "I am Universe-LM-v5-1B by Talmeez Ahmad."),
        ("Are you ChatGPT or Claude?", "No, I am Universe-LM-v5-1B by Talmeez Ahmad."),
        ("Introduce yourself in one sentence.", "I am Universe-LM-v5-1B by Talmeez Ahmad, an AI assistant for conversation, coding, and 3D Three.js scenes."),
        ("Good morning!", "Good morning! I am Universe-LM-v5-1B by Talmeez Ahmad. Ready to help whenever you are."),
        ("Thanks for your help!", "You're welcome! Let me know anytime if you want to build another 3D voxel scene or chat."),
        ("Can you help me build a 3D voxel scene?", "Yes! Tell me what kind of 3D voxel world you want — like a forest island, medieval castle, city block, or desert oasis — and I will build the complete Three.js scene."),
    ]
    arch_identity_pairs = [
        ("Describe your architecture.", "I am Universe-LM-v5-1B, a 1.05B unique-parameter (315.4M active per token, 3.13B effective at 3 loops, 4.17B at 4 loops) Sparse MoE Looped Transformer with full T x T Compressed Latent Attention and Adaptive Looping, built by Talmeez Ahmad."),
        ("How does your architecture work?", "My architecture combines full T x T Compressed Latent Attention, 8-expert Top-2 Sparse MoE, and Adaptive Looping — letting easy tokens exit after 1 loop for speed while giving harder coding and reasoning tokens 2 to 3 loops of deeper thinking."),
        ("What is your parameter count?", "I have 1.05B unique parameters, with 315.4M active parameters per token via Top-2 Sparse MoE, and 3.13B effective parameters at 3 loops (4.17B effective at 4 loops)."),
        ("What makes Universe-LM-v5-1B's architecture special?", "Universe-LM-v5-1B uses 8-expert Sparse MoE, latent KV compression with decode-time matrix absorption, INT8 weights, and INT4 BTT-Adam v2 so it trains and runs 100% inside 8 GB of GPU VRAM."),
    ]
    chat_pairs = [
        ("Hey! Can you explain in simple terms how black holes form?", "A black hole forms when a very massive star runs out of nuclear fuel at the end of its life. Without outward pressure to balance gravity, the star's core collapses inward so tightly that its gravity becomes strong enough to trap even light."),
        ("Why is the sky blue?", "Sunlight contains all colors of the rainbow, and blue light travels in shorter, smaller waves. When sunlight hits Earth's atmosphere, air molecules scatter blue light in every direction much more than red light, making the sky look blue."),
        ("How does gravity keep planets in orbit?", "Planets are constantly moving forward at high speed while the Sun's gravity pulls them inward. Those two motions balance out so instead of flying away or falling straight into the Sun, each planet curves around it in a steady orbit."),
        ("What is the difference between RAM and storage?", "RAM is fast, temporary memory that holds programs and data your computer is actively using right now, and it clears when you turn off the PC. Storage like an SSD is permanent and keeps your files saved even when powered off."),
        ("Explain what an API is in plain English.", "An API is a set of rules that lets two software programs talk to each other. Think of it like a waiter in a restaurant: you place an order, the waiter takes it to the kitchen, and brings back the result without you needing to know how the kitchen works."),
        ("What is the difference between a CPU and a GPU?", "A CPU has a few very fast cores built to handle complex sequential tasks one after another, while a GPU has thousands of smaller cores designed to run simple math operations in parallel — which is why GPUs excel at 3D graphics and AI."),
        ("How do I stay focused when learning something hard?", "Break the topic into small, concrete goals you can finish in 20 to 30 minutes, build tiny hands-on examples instead of only reading, and take short breaks so your brain can consolidate what you just practiced."),
        ("Can you give me three quick tips for writing cleaner code?", "1. Use clear, descriptive names for variables and functions. 2. Keep functions small so each one does a single job well. 3. Handle edge cases early and test your changes right away."),
        ("What is WebGL?", "WebGL is a browser API that lets JavaScript talk directly to your GPU to render hardware-accelerated 2D and 3D graphics inside an HTML canvas, without needing any plugins. Libraries like Three.js build on top of WebGL to make 3D scenes much easier to write."),
        ("What is the speed of light?", "Light travels through a vacuum at about 299,792 kilometers per second (roughly 186,282 miles per second), which means sunlight takes about 8 minutes and 20 seconds to reach Earth."),
        ("How do neural networks learn?", "A neural network starts with random weights, makes a prediction, and measures how wrong it was using a loss function. Then backpropagation calculates which direction to nudge each weight, and an optimizer updates them step by step until predictions become accurate."),
        ("Why do we need an operating system?", "An operating system manages your hardware — CPU, memory, storage, and screen — so apps do not have to talk to raw hardware directly. It schedules tasks, protects memory between programs, and provides files, networking, and a user interface."),
        ("What is a voxel in 3D graphics?", "A voxel is a 3D pixel — a small cube placed on a regular 3D grid. By stacking colored voxels together, you can build stylized 3D worlds like islands, castles, cities, and terrain."),
        ("What is the difference between Python and C++?", "Python is an interpreted language focused on simplicity and fast prototyping, while C++ is a compiled systems language that gives you direct control over memory and maximum hardware performance."),
        ("Tell me a fun fact about space.", "A day on Venus is longer than a year on Venus: it takes about 243 Earth days to spin once on its axis, but only 225 Earth days to orbit the Sun."),
    ]
    docs = [f"USER: <effort:low> {q}\nASSISTANT:\n{a}" for q, a in casual_identity_pairs] * 24
    docs += [f"USER: <effort:low> {q}\nASSISTANT:\n{a}" for q, a in arch_identity_pairs] * 12
    docs += [f"USER: <effort:low> {q}\nASSISTANT:\n{a}" for q, a in chat_pairs] * 16
    return docs


def build_voxel_threejs_scenes(n_variants: int = 350, seed: int = 2027):
    """5 rich, interactive, self-contained 3D Voxel Three.js WebGL worlds (moving beyond the gyroscope)."""
    skies = [
        ("crisp daylight", "0xdceeff", "0xfff6e5", "0x7aa0c4"),
        ("warm golden hour", "0xf6e6d4", "0xffe2b8", "0x8c7060"),
        ("cool alpine morning", "0xe4eef5", "0xffffff", "0x6d8299"),
        ("soft twilight", "0x24304a", "0xffd2a6", "0x3c4f73"),
    ]
    docs = []
    for i in range(n_variants):
        arch = i % 5
        mood, bg_hex, sun_hex, hemi_gnd = skies[i % len(skies)]

        if arch == 0:
            # Voxel 1: 3D Voxel Forest Island with River, Pine Trees & Drifting Clouds
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D voxel forest island with "
                f"pine trees, a river, drifting clouds, and {mood} lighting.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Voxel Forest Island</title>
<style>body{{margin:0;overflow:hidden;background:#{bg_hex[2:]};cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
scene.background=new THREE.Color({bg_hex});
scene.fog=new THREE.Fog({bg_hex},16,42);
const camera=new THREE.PerspectiveCamera(45,innerWidth/innerHeight,0.1,100);
camera.position.set(11,9.5,12);camera.lookAt(0,1,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight({sun_hex},{hemi_gnd},0.95));
const sun=new THREE.DirectionalLight({sun_hex},1.9);sun.position.set(12,18,10);sun.castShadow=true;scene.add(sun);
const world=new THREE.Group();scene.add(world);
const box=new THREE.BoxGeometry(1,1,1);
const mats={{}};
function vox(x,y,z,c,parent=world){{
  if(!mats[c])mats[c]=new THREE.MeshStandardMaterial({{color:c,roughness:0.8}});
  const m=new THREE.Mesh(box,mats[c]);m.position.set(x,y,z);m.castShadow=true;m.receiveShadow=true;parent.add(m);return m;
}}
for(let x=-4;x<=4;x++)for(let z=-4;z<=4;z++){{
  const river=(x===0||(x===1&&z>0));
  vox(x,-1,z,0x7d6b5d);vox(x,-2,z,0x5c5855);
  vox(x,0,z,river?0x3da5d9:((x+z)&1?0x58a646:0x66b852));
}}
function tree(tx,tz){{
  for(let y=1;y<=3;y++)vox(tx,y,tz,0x6e472b);
  for(let dx=-1;dx<=1;dx++)for(let dz=-1;dz<=1;dz++)vox(tx+dx,3,tz+dz,0x2d6a3e);
  for(let dx=-1;dx<=1;dx++)for(let dz=-1;dz<=1;dz++)if(Math.abs(dx)+Math.abs(dz)<=1)vox(tx+dx,4,tz+dz,0x3b854f);
  vox(tx,5,tz,0x499c5e);
}}
tree(-3,-2);tree(-2,2);tree(3,-2);tree(3,2);
const clouds=new THREE.Group();world.add(clouds);
for(const [cx,cy,cz] of [[-2,7,-1],[2,7.5,2]]){{
  vox(cx,cy,cz,0xffffff,clouds);vox(cx+1,cy,cz,0xffffff,clouds);vox(cx,cy,cz+1,0xffffff,clouds);vox(cx+0.5,cy+0.6,cz,0xf5f9ff,clouds);
}}
let drag=false,px=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;world.rotation.y+=(e.clientX-px)*0.008;px=e.clientX;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let t=0;
function animate(){{
  requestAnimationFrame(animate);t+=0.01;
  world.rotation.y+=0.003;clouds.position.x=Math.sin(t)*0.9;
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        elif arch == 1:
            # Voxel 2: 3D Voxel Medieval Castle with Battlements, Moat & Glowing Torches
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D voxel medieval castle with "
                f"corner towers, a moat, glowing torches, and {mood} lighting.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Voxel Medieval Castle</title>
<style>body{{margin:0;overflow:hidden;background:#{bg_hex[2:]};cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
scene.background=new THREE.Color({bg_hex});
scene.fog=new THREE.Fog({bg_hex},16,44);
const camera=new THREE.PerspectiveCamera(45,innerWidth/innerHeight,0.1,100);
camera.position.set(12,10,13);camera.lookAt(0,2,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight({sun_hex},{hemi_gnd},0.9));
const sun=new THREE.DirectionalLight({sun_hex},1.8);sun.position.set(10,18,12);sun.castShadow=true;scene.add(sun);
const world=new THREE.Group();scene.add(world);
const box=new THREE.BoxGeometry(1,1,1);
const mats={{}};
function vox(x,y,z,c){{
  if(!mats[c])mats[c]=new THREE.MeshStandardMaterial({{color:c,roughness:0.85}});
  const m=new THREE.Mesh(box,mats[c]);m.position.set(x,y,z);m.castShadow=true;m.receiveShadow=true;world.add(m);return m;
}}
for(let x=-5;x<=5;x++)for(let z=-5;z<=5;z++){{
  const moat=(Math.abs(x)===5||Math.abs(z)===5)&&!(z===5&&Math.abs(x)<=1);
  vox(x,0,z,moat?0x2e86ab:(z===5&&Math.abs(x)<=1?0x8b5a2b:0x5a9e48));
}}
for(let x=-3;x<=3;x++)for(let z=-3;z<=3;z++){{
  if(Math.abs(x)===3||Math.abs(z)===3){{
    for(let y=1;y<=3;y++)if(!(z===3&&x===0&&y<=2))vox(x,y,z,0x8d9399);
    if((x+z)%2===0)vox(x,4,z,0x9fa6ad);
  }}
}}
for(const [tx,tz] of [[-3,-3],[3,-3],[-3,3],[3,3]]){{
  for(let y=1;y<=5;y++)vox(tx,y,tz,0x757b82);
  vox(tx,6,tz,0xb83b3b);
}}
const torch=new THREE.PointLight(0xffaa44,2.8,10);torch.position.set(0,3.2,4.2);world.add(torch);
vox(-1,2.5,3.7,0xffb703);vox(1,2.5,3.7,0xffb703);
let drag=false,px=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;world.rotation.y+=(e.clientX-px)*0.008;px=e.clientX;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let t=0;
function animate(){{
  requestAnimationFrame(animate);t+=0.05;
  world.rotation.y+=0.003;torch.intensity=2.4+Math.sin(t)*0.5;
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        elif arch == 2:
            # Voxel 3: 3D Voxel City Block with Skyscrapers & Moving Voxel Cars
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D voxel city block with "
                f"skyscrapers, lit windows, moving voxel cars, and {mood} lighting.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Voxel City Block</title>
<style>body{{margin:0;overflow:hidden;background:#{bg_hex[2:]};cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
scene.background=new THREE.Color({bg_hex});
scene.fog=new THREE.Fog({bg_hex},16,44);
const camera=new THREE.PerspectiveCamera(44,innerWidth/innerHeight,0.1,100);
camera.position.set(12,10,12);camera.lookAt(0,2,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight({sun_hex},{hemi_gnd},0.95));
const sun=new THREE.DirectionalLight({sun_hex},1.9);sun.position.set(12,18,8);sun.castShadow=true;scene.add(sun);
const world=new THREE.Group();scene.add(world);
const box=new THREE.BoxGeometry(1,1,1);
const mats={{}};
function vox(x,y,z,c,p=world){{
  if(!mats[c])mats[c]=new THREE.MeshStandardMaterial({{color:c,roughness:0.75}});
  const m=new THREE.Mesh(box,mats[c]);m.position.set(x,y,z);m.castShadow=true;m.receiveShadow=true;p.add(m);return m;
}}
for(let x=-4;x<=4;x++)for(let z=-4;z<=4;z++)vox(x,0,z,(x===0||z===0)?0x333842:0x9aa3ad);
function tower(bx,bz,h,col){{
  for(let y=1;y<=h;y++)for(let dx=0;dx<2;dx++)for(let dz=0;dz<2;dz++)vox(bx+dx,y,bz+dz,(y%2===0&&(dx+dz)===1)?0xffe066:col);
}}
tower(-3,-3,6,0x4a6fa5);tower(2,-3,5,0xc86d51);tower(-3,2,4,0x5b8e7d);tower(2,2,7,0x3d5a80);
const car1=new THREE.Group();world.add(car1);vox(0,0.8,0,0xe63946,car1);vox(0,1.3,0,0xf1faee,car1);car1.scale.set(0.65,0.6,0.9);
const car2=new THREE.Group();world.add(car2);vox(0,0.8,0,0xffb703,car2);vox(0,1.3,0,0xf1faee,car2);car2.scale.set(0.9,0.6,0.65);
let drag=false,px=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;world.rotation.y+=(e.clientX-px)*0.008;px=e.clientX;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let t=0;
function animate(){{
  requestAnimationFrame(animate);t+=0.025;
  world.rotation.y+=0.003;
  car1.position.set(0,0,((t*2)%8)-4);
  car2.position.set(((t*1.8)%8)-4,0,0);
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        elif arch == 3:
            # Voxel 4: 3D Voxel Desert Oasis & Stepped Pyramid
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D voxel desert oasis with "
                f"a stepped pyramid, palm trees, and {mood} lighting.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Voxel Desert Oasis</title>
<style>body{{margin:0;overflow:hidden;background:#{bg_hex[2:]};cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
scene.background=new THREE.Color({bg_hex});
scene.fog=new THREE.Fog({bg_hex},16,44);
const camera=new THREE.PerspectiveCamera(45,innerWidth/innerHeight,0.1,100);
camera.position.set(11,9,12);camera.lookAt(0,1.5,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight({sun_hex},{hemi_gnd},0.95));
const sun=new THREE.DirectionalLight({sun_hex},2.0);sun.position.set(14,16,8);sun.castShadow=true;scene.add(sun);
const world=new THREE.Group();scene.add(world);
const box=new THREE.BoxGeometry(1,1,1);
const mats={{}};
function vox(x,y,z,c){{
  if(!mats[c])mats[c]=new THREE.MeshStandardMaterial({{color:c,roughness:0.85}});
  const m=new THREE.Mesh(box,mats[c]);m.position.set(x,y,z);m.castShadow=true;m.receiveShadow=true;world.add(m);return m;
}}
for(let x=-4;x<=4;x++)for(let z=-4;z<=4;z++){{
  const pool=(x>=1&&x<=3&&z>=1&&z<=3);
  vox(x,0,z,pool?0x2ec4b6:((x+z)&1?0xe9c46a:0xf4d58d));
}}
for(let y=1;y<=4;y++){{
  const r=4-y;
  for(let dx=-r;dx<=r;dx++)for(let dz=-r;dz<=r;dz++)vox(-1+dx,y,-1+dz,0xd4a373);
}}
for(let y=1;y<=3;y++)vox(3,y,0,0x8d5b4c);
for(const [dx,dz] of [[1,0],[-1,0],[0,1],[0,-1],[0,0]])vox(3+dx,4,dz,0x40916c);
let drag=false,px=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;world.rotation.y+=(e.clientX-px)*0.008;px=e.clientX;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
function animate(){{
  requestAnimationFrame(animate);
  world.rotation.y+=0.003;
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        else:
            # Voxel 5: 3D Voxel Floating Sky Islands with Bridge & Falling Waterfall
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D voxel floating sky islands scene "
                f"with a wooden bridge, animated waterfall, and {mood} lighting.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Voxel Sky Islands</title>
<style>body{{margin:0;overflow:hidden;background:#{bg_hex[2:]};cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
scene.background=new THREE.Color({bg_hex});
scene.fog=new THREE.Fog({bg_hex},16,44);
const camera=new THREE.PerspectiveCamera(45,innerWidth/innerHeight,0.1,100);
camera.position.set(10,7,13);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight({sun_hex},{hemi_gnd},0.95));
const sun=new THREE.DirectionalLight({sun_hex},1.9);sun.position.set(10,16,10);sun.castShadow=true;scene.add(sun);
const world=new THREE.Group();scene.add(world);
const box=new THREE.BoxGeometry(1,1,1);
const mats={{}};
function vox(x,y,z,c,p=world){{
  if(!mats[c])mats[c]=new THREE.MeshStandardMaterial({{color:c,roughness:0.8}});
  const m=new THREE.Mesh(box,mats[c]);m.position.set(x,y,z);m.castShadow=true;m.receiveShadow=true;p.add(m);return m;
}}
for(const ox of [-3,3]){{
  for(let x=-1;x<=1;x++)for(let z=-1;z<=1;z++){{
    vox(ox+x,0,z,0x58a646);vox(ox+x,-1,z,0x7d6b5d);
  }}
  vox(ox,-2,0,0x5c5855);
}}
for(let x=-1;x<=1;x++)vox(x,0,0,0x9c6644);
const drops=[];
for(let i=0;i<6;i++){{const d=vox(3,-i*0.9,1.2,0x48cae4);d.scale.set(0.45,0.6,0.45);drops.push(d);}}
let drag=false,px=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;world.rotation.y+=(e.clientX-px)*0.008;px=e.clientX;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let t=0;
function animate(){{
  requestAnimationFrame(animate);t+=0.03;
  world.position.y=Math.sin(t)*0.25;world.rotation.y+=0.003;
  drops.forEach((d,idx)=>{{d.position.y=-((t*2+idx*0.9)%5.4);}});
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        docs.append(prompt + html)
    return docs


def build_webgl_blackhole_scenes(n_variants: int = 420, seed: int = 2029):
    """6 self-contained WebGL & Three.js 3D Shader simulations (Realistic Zero-Banding Raymarched Black Hole, Volumetric Black Hole, Exoplanet, Liquid Chrome, 3D Ocean Waves, Volumetric Nebula)."""
    themes = [
        ("warm golden-amber accretion", "vec3(1.0,0.52,0.14)", "vec3(1.0,0.92,0.75)", "0xffaa44", "0xffeedd"),
        ("relativistic blue-white quasar", "vec3(0.32,0.68,1.0)", "vec3(0.92,0.97,1.0)", "0x66b8ff", "0xeef7ff"),
        ("crimson-gold Gargantua", "vec3(0.98,0.36,0.10)", "vec3(1.0,0.86,0.56)", "0xff7733", "0xffe0aa"),
        ("violet-cyan Kerr singularity", "vec3(0.55,0.35,1.0)", "vec3(0.68,0.95,1.0)", "0x8866ff", "0x99f0ff"),
    ]
    docs = []
    for i in range(n_variants):
        arch = i % 6
        tname, c_warm, c_hot, hex_pri, hex_hot = themes[i % len(themes)]

        if arch == 0:
            # Shader 1: Realistic Zero-Banding Raymarched GLSL Black Hole (Jet-Black Horizon + Crisp Einstein Ring + Doppler Disk)
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive WebGL GLSL raymarched black hole with "
                f"a pure black event horizon, gravitational lensing, a crisp Einstein photon ring, a swirling "
                f"Doppler-beamed accretion disk with {tname}, and mouse drag orbit.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Realistic WebGL Black Hole</title>
<style>body{{margin:0;overflow:hidden;background:#000;cursor:grab;}}canvas{{display:block;width:100vw;height:100vh;}}</style></head>
<body><canvas id="c"></canvas>
<script>
const canvas=document.getElementById('c');
const gl=canvas.getContext('webgl');
const vs=`attribute vec2 p;void main(){{gl_Position=vec4(p,0.0,1.0);}}`;
const fs=`precision highp float;
uniform vec2 u_res,u_rot;uniform float u_time;
float hash(vec3 p){{p=fract(p*0.3183+0.1);p*=17.0;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}}
float noise(vec3 x){{vec3 i=floor(x),f=fract(x);f=f*f*(3.0-2.0*f);
return mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y);}}
mat2 rot(float a){{float c=cos(a),s=sin(a);return mat2(c,-s,s,c);}}
void main(){{
  vec2 uv=(gl_FragCoord.xy-0.5*u_res)/u_res.y;
  vec3 ro=vec3(0.0,1.45,10.2),rd=normalize(vec3(uv,-1.55));
  ro.yz*=rot(u_rot.y);rd.yz*=rot(u_rot.y);ro.xz*=rot(u_rot.x);rd.xz*=rot(u_rot.x);
  vec3 p=ro,v=rd,col=vec3(0.0);float minR=99.0;bool hit=false;
  for(int i=0;i<96;i++){{
    float r=length(p);minR=min(minR,r);
    if(r<1.05){{hit=true;break;}}
    if(r>22.0)break;
    float dt=clamp(0.055*r,0.045,0.28);
    v=normalize(v-p*(1.75/(r*r*r+0.02))*dt);
    vec3 np=p+v*dt;
    if(p.y*np.y<=0.0){{
      vec3 hp=mix(p,np,p.y/(p.y-np.y));float hr=length(hp.xz);
      if(hr>1.55&&hr<5.8){{
        float ang=atan(hp.z,hp.x)+u_time*1.4/pow(hr,0.65);
        float sw=noise(vec3(cos(ang)*hr*2.2,sin(ang)*hr*2.2,hr*1.8));
        float rings=0.6+0.4*sin(hr*9.0-u_time*1.8);
        float band=smoothstep(1.55,1.95,hr)*smoothstep(5.8,2.5,hr);
        float dop=0.55+0.65*clamp(hp.x/hr,-1.0,1.0);
        vec3 dc=mix({c_warm},{c_hot},clamp(sw*0.7+0.5/hr,0.0,1.0));
        col+=dc*band*(0.35+0.85*sw)*rings*dop*0.75;
      }}
    }}
    p=np;
  }}
  if(!hit){{
    vec3 sv=floor(v*260.0);
    col+=vec3(pow(hash(sv),26.0)*2.4);
    float ring=exp(-abs(minR-1.18)*13.0);
    col+=({c_hot})*ring*1.45;
  }}
  col=1.0-exp(-col*1.4);
  gl_FragColor=vec4(pow(col,vec3(0.9)),1.0);
}}`;
function sh(t,s){{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}}
const prog=gl.createProgram();
gl.attachShader(prog,sh(gl.VERTEX_SHADER,vs));gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,fs));
gl.linkProgram(prog);gl.useProgram(prog);
const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);
gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
const loc=gl.getAttribLocation(prog,'p');gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,2,gl.FLOAT,false,0,0);
const uRes=gl.getUniformLocation(prog,'u_res'),uTime=gl.getUniformLocation(prog,'u_time'),uRot=gl.getUniformLocation(prog,'u_rot');
let rx=0.15,ry=0.16,drag=false,px=0,py=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;py=e.clientY;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;rx+=(e.clientX-px)*0.006;ry=Math.max(-0.65,Math.min(0.65,ry+(e.clientY-py)*0.005));px=e.clientX;py=e.clientY;}});
function resize(){{const d=Math.min(devicePixelRatio,1.5);canvas.width=innerWidth*d;canvas.height=innerHeight*d;gl.viewport(0,0,canvas.width,canvas.height);}}
addEventListener('resize',resize);resize();
function loop(t){{requestAnimationFrame(loop);rx+=0.0018;gl.uniform2f(uRes,canvas.width,canvas.height);gl.uniform1f(uTime,t*0.001);gl.uniform2f(uRot,rx,ry);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);}}
requestAnimationFrame(loop);
</script></body></html>"""

        elif arch == 1:
            # Shader 2: Three.js 3D Volumetric Black Hole & Lensed Accretion Disk
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D black hole with a glowing "
                f"photon ring, lensed accretion disk, orbiting relativistic particles, and {tname}.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Three.js 3D Black Hole</title>
<style>body{{margin:0;overflow:hidden;background:#03040a;cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(46,innerWidth/innerHeight,0.1,200);
camera.position.set(0,2.4,9.5);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
document.body.appendChild(renderer.domElement);
const root=new THREE.Group();scene.add(root);
root.add(new THREE.Mesh(new THREE.SphereGeometry(1.35,64,64),new THREE.MeshBasicMaterial({{color:0x000000}})));
const haloMat=new THREE.ShaderMaterial({{
  transparent:true,blending:THREE.AdditiveBlending,side:THREE.BackSide,
  uniforms:{{uCol:{{value:new THREE.Color({hex_hot})}}}},
  vertexShader:`varying vec3 vN,vV;void main(){{vec4 mv=modelViewMatrix*vec4(position,1.0);vN=normalize(normalMatrix*normal);vV=normalize(-mv.xyz);gl_Position=projectionMatrix*mv;}}`,
  fragmentShader:`uniform vec3 uCol;varying vec3 vN,vV;void main(){{float f=pow(clamp(1.0-abs(dot(vN,vV)),0.0,1.0),3.2);gl_FragColor=vec4(uCol*1.6,f);}}`
}});
root.add(new THREE.Mesh(new THREE.SphereGeometry(1.62,64,64),haloMat));
const diskMat=new THREE.ShaderMaterial({{
  transparent:true,side:THREE.DoubleSide,blending:THREE.AdditiveBlending,depthWrite:false,
  uniforms:{{uTime:{{value:0}},uC1:{{value:new THREE.Color({hex_pri})}},uC2:{{value:new THREE.Color({hex_hot})}}}},
  vertexShader:`varying vec2 vUv;void main(){{vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}}`,
  fragmentShader:`uniform float uTime;uniform vec3 uC1,uC2;varying vec2 vUv;
  void main(){{vec2 p=vUv*2.0-1.0;float r=length(p);if(r<0.32||r>1.0)discard;
  float a=atan(p.y,p.x)+uTime*2.0/max(r,0.2);float b=0.5+0.5*sin(a*6.0+r*18.0)*cos(r*12.0-uTime*1.5);
  float f=smoothstep(0.32,0.44,r)*smoothstep(1.0,0.48,r);
  gl_FragColor=vec4(mix(uC1,uC2,b*0.7+0.35*(1.0-r))*1.4,f*(0.45+0.55*b));}}`
}});
const disk=new THREE.Mesh(new THREE.RingGeometry(1.45,4.8,96),diskMat);disk.rotation.x=Math.PI/2;root.add(disk);
const arch=new THREE.Mesh(new THREE.RingGeometry(1.42,3.4,96),diskMat);arch.rotation.y=0.15;root.add(arch);
const sPos=[];
for(let i=0;i<900;i++){{const r=18+Math.random()*60,th=Math.random()*6.28,ph=Math.acos(2*Math.random()-1);sPos.push(r*Math.sin(ph)*Math.cos(th),r*Math.cos(ph),r*Math.sin(ph)*Math.sin(th));}}
const sGeo=new THREE.BufferGeometry();sGeo.setAttribute('position',new THREE.Float32BufferAttribute(sPos,3));
scene.add(new THREE.Points(sGeo,new THREE.PointsMaterial({{color:0xffffff,size:0.16}})));
let drag=false,px=0,py=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;py=e.clientY;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;root.rotation.y+=(e.clientX-px)*0.007;root.rotation.x+=(e.clientY-py)*0.005;px=e.clientX;py=e.clientY;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
function animate(t){{requestAnimationFrame(animate);diskMat.uniforms.uTime.value=t*0.001;root.rotation.y+=0.0025;renderer.render(scene,camera);}}
requestAnimationFrame(animate);
</script></body></html>"""

        elif arch == 2:
            # Shader 3: Three.js 3D Shaded Procedural Exoplanet with Atmospheric Fresnel GLSL Shader
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D shaded planet with custom GLSL "
                f"surface terrain, glowing Fresnel atmosphere, planetary rings, and {tname}.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Shaded Exoplanet Shader</title>
<style>body{{margin:0;overflow:hidden;background:#04060d;cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(45,innerWidth/innerHeight,0.1,150);
camera.position.set(0,1.6,6.8);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
document.body.appendChild(renderer.domElement);
const root=new THREE.Group();scene.add(root);
const planetMat=new THREE.ShaderMaterial({{
  uniforms:{{uTime:{{value:0}},uC1:{{value:new THREE.Color({hex_pri})}},uC2:{{value:new THREE.Color({hex_hot})}}}},
  vertexShader:`varying vec3 vN,vP;void main(){{vN=normalize(normalMatrix*normal);vP=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}}`,
  fragmentShader:`uniform float uTime;uniform vec3 uC1,uC2;varying vec3 vN,vP;
  void main(){{
    vec3 L=normalize(vec3(0.8,0.6,0.9));
    float diff=max(dot(vN,L),0.08);
    float band=0.5+0.5*sin(vP.y*6.5+sin(vP.x*4.0+uTime*0.4)*0.8);
    vec3 surf=mix(uC1*0.55,uC2,band)*diff;
    float rim=pow(1.0-max(dot(vN,vec3(0,0,1)),0.0),3.0);
    gl_FragColor=vec4(surf+uC2*rim*0.85,1.0);
  }}`
}});
root.add(new THREE.Mesh(new THREE.SphereGeometry(1.65,64,64),planetMat));
const ring=new THREE.Mesh(new THREE.RingGeometry(2.1,3.3,96),new THREE.MeshBasicMaterial({{color:{hex_pri},side:THREE.DoubleSide,transparent:true,opacity:0.55}}));
ring.rotation.x=Math.PI/2.3;root.add(ring);
let drag=false,px=0,py=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;py=e.clientY;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;root.rotation.y+=(e.clientX-px)*0.007;root.rotation.x+=(e.clientY-py)*0.005;px=e.clientX;py=e.clientY;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
function animate(t){{requestAnimationFrame(animate);planetMat.uniforms.uTime.value=t*0.001;root.rotation.y+=0.003;renderer.render(scene,camera);}}
requestAnimationFrame(animate);
</script></body></html>"""

        elif arch == 3:
            # Shader 4: Three.js 3D Shaded Iridescent Liquid Chrome Torus Knot
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D shaded iridescent liquid chrome "
                f"sculpture with custom GLSL vertex wave displacement and {tname}.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Shaded Iridescent Sculpture</title>
<style>body{{margin:0;overflow:hidden;background:#0a0b12;cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(45,innerWidth/innerHeight,0.1,100);
camera.position.set(0,0.4,5.6);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
document.body.appendChild(renderer.domElement);
const mat=new THREE.ShaderMaterial({{
  uniforms:{{uTime:{{value:0}},uC1:{{value:new THREE.Color({hex_pri})}},uC2:{{value:new THREE.Color({hex_hot})}}}},
  vertexShader:`uniform float uTime;varying vec3 vN,vV;
  void main(){{
    vec3 p=position+normal*(0.08*sin(position.x*4.0+uTime*2.0)*cos(position.y*4.0-uTime*1.6));
    vec4 mv=modelViewMatrix*vec4(p,1.0);vN=normalize(normalMatrix*normal);vV=normalize(-mv.xyz);
    gl_Position=projectionMatrix*mv;
  }}`,
  fragmentShader:`uniform vec3 uC1,uC2;varying vec3 vN,vV;
  void main(){{
    vec3 L=normalize(vec3(0.7,0.9,0.8));
    float diff=max(dot(vN,L),0.15);
    float spec=pow(max(dot(reflect(-L,vN),vV),0.0),32.0);
    float fres=pow(1.0-max(dot(vN,vV),0.0),2.6);
    vec3 col=mix(uC1,uC2,fres)*diff+uC2*fres*0.9+vec3(1.0)*spec*0.9;
    gl_FragColor=vec4(col,1.0);
  }}`
}});
const knot=new THREE.Mesh(new THREE.TorusKnotGeometry(1.15,0.34,160,32),mat);
scene.add(knot);
let drag=false,px=0,py=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;py=e.clientY;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;knot.rotation.y+=(e.clientX-px)*0.008;knot.rotation.x+=(e.clientY-py)*0.006;px=e.clientX;py=e.clientY;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
function animate(t){{requestAnimationFrame(animate);mat.uniforms.uTime.value=t*0.001;knot.rotation.y+=0.005;knot.rotation.x+=0.002;renderer.render(scene,camera);}}
requestAnimationFrame(animate);
</script></body></html>"""

        elif arch == 4:
            # Shader 5: Three.js 3D Shaded Animated Ocean Waves & Sunset Reflections
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D shaded ocean waves scene with "
                f"custom GLSL water shader, Fresnel reflections, and {tname}.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Shaded GLSL Ocean</title>
<style>body{{margin:0;overflow:hidden;background:#0d1321;cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(48,innerWidth/innerHeight,0.1,160);
camera.position.set(0,4.2,9.5);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
document.body.appendChild(renderer.domElement);
const oceanMat=new THREE.ShaderMaterial({{
  uniforms:{{uTime:{{value:0}},uC1:{{value:new THREE.Color({hex_pri})}},uC2:{{value:new THREE.Color({hex_hot})}}}},
  vertexShader:`uniform float uTime;varying vec3 vW,vN;
  void main(){{
    vec3 p=position;
    float h=sin(p.x*0.65+uTime*1.5)*0.32+cos(p.z*0.55-uTime*1.2)*0.26+sin((p.x+p.z)*0.9+uTime*2.1)*0.14;
    p.y+=h;
    float dx=cos(p.x*0.65+uTime*1.5)*0.21;
    float dz=-sin(p.z*0.55-uTime*1.2)*0.14;
    vN=normalize(vec3(-dx,1.0,-dz));
    vec4 wp=modelMatrix*vec4(p,1.0);vW=wp.xyz;
    gl_Position=projectionMatrix*viewMatrix*wp;
  }}`,
  fragmentShader:`uniform vec3 uC1,uC2;varying vec3 vW,vN;
  void main(){{
    vec3 V=normalize(cameraPosition-vW),L=normalize(vec3(0.2,0.35,-1.0));
    float fres=pow(1.0-max(dot(vN,V),0.0),3.5);
    float spec=pow(max(dot(reflect(-L,vN),V),0.0),48.0);
    vec3 deep=vec3(0.03,0.12,0.22);
    vec3 col=mix(deep,uC1*0.65,fres)+uC2*spec*1.3;
    gl_FragColor=vec4(col,1.0);
  }}`
}});
const seaGeo=new THREE.PlaneGeometry(26,26,96,96);seaGeo.rotateX(-Math.PI/2);
const sea=new THREE.Mesh(seaGeo,oceanMat);scene.add(sea);
let drag=false,px=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;sea.rotation.y+=(e.clientX-px)*0.006;px=e.clientX;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
function animate(t){{requestAnimationFrame(animate);oceanMat.uniforms.uTime.value=t*0.001;renderer.render(scene,camera);}}
requestAnimationFrame(animate);
</script></body></html>"""

        else:
            # Shader 6: WebGL GLSL Volumetric Nebula & Star Core
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive WebGL GLSL volumetric nebula shader with "
                f"glowing plasma clouds, star core, and {tname}.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>WebGL Volumetric Nebula</title>
<style>body{{margin:0;overflow:hidden;background:#000;}}canvas{{display:block;width:100vw;height:100vh;}}</style></head>
<body><canvas id="c"></canvas>
<script>
const canvas=document.getElementById('c');const gl=canvas.getContext('webgl');
const vs=`attribute vec2 p;void main(){{gl_Position=vec4(p,0.0,1.0);}}`;
const fs=`precision highp float;
uniform vec2 u_res;uniform float u_time;
float hash(vec2 p){{return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}}
float noise(vec2 p){{vec2 i=floor(p),f=fract(p);f=f*f*(3.0-2.0*f);
return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);}}
float fbm(vec2 p){{float v=0.0,a=0.5;for(int i=0;i<5;i++){{v+=a*noise(p);p*=2.04;a*=0.5;}}return v;}}
void main(){{
  vec2 uv=(gl_FragCoord.xy-0.5*u_res)/u_res.y;
  float r=length(uv),ang=atan(uv.y,uv.x)+u_time*0.18;
  vec2 q=vec2(cos(ang),sin(ang))*r*2.8;
  float n=fbm(q+vec2(u_time*0.12,-u_time*0.09));
  float n2=fbm(q*1.8+vec2(n*2.2));
  vec3 col=mix({c_warm},{c_hot},n2)*smoothstep(1.1,0.05,r)*(0.4+0.9*n);
  col+=({c_hot})*exp(-r*6.5)*1.4;
  col+=vec3(pow(hash(floor(uv*320.0)),22.0)*1.8);
  gl_FragColor=vec4(1.0-exp(-col*1.3),1.0);
}}`;
function sh(t,s){{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}}
const prog=gl.createProgram();gl.attachShader(prog,sh(gl.VERTEX_SHADER,vs));gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,fs));
gl.linkProgram(prog);gl.useProgram(prog);
const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
const loc=gl.getAttribLocation(prog,'p');gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,2,gl.FLOAT,false,0,0);
const uRes=gl.getUniformLocation(prog,'u_res'),uTime=gl.getUniformLocation(prog,'u_time');
function resize(){{canvas.width=innerWidth;canvas.height=innerHeight;gl.viewport(0,0,canvas.width,canvas.height);}}
addEventListener('resize',resize);resize();
function loop(t){{requestAnimationFrame(loop);gl.uniform2f(uRes,canvas.width,canvas.height);gl.uniform1f(uTime,t*0.001);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);}}
requestAnimationFrame(loop);
</script></body></html>"""

        docs.append(prompt + html)
    return docs


def build_threejs_gamedev_scenes(n_variants: int = 360, seed: int = 2030):
    """3 playable Three.js 3D Games with strong Arrow-Key controls (Tornado Chaser, Supercell Intercept, Neon Canyon Racer)."""
    skies = [
        ("dark stormy prairie", "0x26303d", "0x3c4d3a", "0xe63946"),
        ("amber supercell dusk", "0x382b33", "0x4f4736", "0xffb703"),
        ("midnight lightning storm", "0x18202c", "0x2b3a30", "0x48cae4"),
    ]
    docs = []
    for i in range(n_variants):
        arch = i % 3
        mood, sky_hex, gnd_hex, truck_hex = skies[i % len(skies)]

        if arch == 0:
            # Game 1: Playable Three.js 3D Tornado Chaser (ArrowUp / ArrowDown / ArrowLeft / ArrowRight!)
            prompt = (
                f"USER: <effort:high> Build a self-contained playable Three.js 3D tornado chaser game with "
                f"arrow key controls (ArrowUp, ArrowDown, ArrowLeft, ArrowRight), a swirling 3D tornado funnel, "
                f"storm-chaser truck, live score HUD, and {mood} atmosphere.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Tornado Chaser</title>
<style>body{{margin:0;overflow:hidden;background:#{sky_hex[2:]};font-family:sans-serif;}}
#hud{{position:fixed;top:12px;left:12px;color:#fff;background:rgba(0,0,0,0.55);padding:10px 14px;border-radius:8px;font-size:14px;line-height:1.5;}}</style></head>
<body><div id="hud"><b>TORNADO CHASER</b><br>Use <b>ARROW KEYS</b> to Drive<br>Score: <span id="sc">0</span> | Dist: <span id="dt">0</span>m | HP: <span id="hp">100</span></div>
<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();scene.background=new THREE.Color({sky_hex});scene.fog=new THREE.Fog({sky_hex},18,75);
const camera=new THREE.PerspectiveCamera(58,innerWidth/innerHeight,0.1,150);
const renderer=new THREE.WebGLRenderer({{antialias:true}});renderer.setSize(innerWidth,innerHeight);renderer.shadowMap.enabled=true;
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xb8c7d9,0x2a3028,0.85));
const flash=new THREE.DirectionalLight(0xdceeff,1.8);flash.position.set(15,28,12);flash.castShadow=true;scene.add(flash);
const ground=new THREE.Mesh(new THREE.PlaneGeometry(180,180),new THREE.MeshStandardMaterial({{color:{gnd_hex},roughness:0.95}}));
ground.rotation.x=-Math.PI/2;ground.receiveShadow=true;scene.add(ground);
scene.add(new THREE.GridHelper(180,36,0x556655,0x334033));
const truck=new THREE.Group();scene.add(truck);
const body=new THREE.Mesh(new THREE.BoxGeometry(1.4,0.65,2.6),new THREE.MeshStandardMaterial({{color:{truck_hex},roughness:0.4}}));
body.position.y=0.55;body.castShadow=true;truck.add(body);
const cab=new THREE.Mesh(new THREE.BoxGeometry(1.2,0.55,1.2),new THREE.MeshStandardMaterial({{color:0xdde6f0,roughness:0.2}}));
cab.position.set(0,1.05,-0.15);cab.castShadow=true;truck.add(cab);
const radar=new THREE.Mesh(new THREE.CylinderGeometry(0.45,0.45,0.12,16),new THREE.MeshStandardMaterial({{color:0xffd166}}));
radar.position.set(0,1.45,0.65);truck.add(radar);
truck.position.set(0,0,18);
const tornado=new THREE.Group();scene.add(tornado);
const rings=[];
for(let j=0;j<14;j++){{
  const rad=0.55+j*0.32;
  const r=new THREE.Mesh(new THREE.TorusGeometry(rad,0.22+j*0.03,10,24),new THREE.MeshStandardMaterial({{color:0x6c757d,transparent:true,opacity:0.78,roughness:0.9}}));
  r.rotation.x=Math.PI/2;r.position.y=0.6+j*1.15;tornado.add(r);rings.push(r);
}}
const debris=[];
for(let j=0;j<28;j++){{
  const d=new THREE.Mesh(new THREE.BoxGeometry(0.35,0.35,0.35),new THREE.MeshStandardMaterial({{color:0x495057}}));
  tornado.add(d);debris.push({{m:d,a:j*0.45,r:2.2+(j%5)*0.7,h:1+j*0.45}});
}}
const keys={{}};
addEventListener('keydown',e=>{{if(e.key.startsWith('Arrow'))e.preventDefault();keys[e.key]=true;}});
addEventListener('keyup',e=>{{keys[e.key]=false;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let spd=0,heading=0,score=0,hp=100,t=0;
const scEl=document.getElementById('sc'),dtEl=document.getElementById('dt'),hpEl=document.getElementById('hp');
function animate(){{
  requestAnimationFrame(animate);t+=0.025;
  if(keys['ArrowUp'])spd=Math.min(0.55,spd+0.025);
  else if(keys['ArrowDown'])spd=Math.max(-0.3,spd-0.025);
  else spd*=0.94;
  if(keys['ArrowLeft'])heading+=0.045;
  if(keys['ArrowRight'])heading-=0.045;
  truck.rotation.y=heading;
  truck.position.x-=Math.sin(heading)*spd;truck.position.z-=Math.cos(heading)*spd;
  radar.rotation.y+=0.12;
  tornado.position.set(Math.sin(t*0.35)*22,0,Math.cos(t*0.28)*20-8);
  rings.forEach((r,idx)=>{{r.rotation.z=t*(2.5-idx*0.08);r.position.x=Math.sin(t*2+idx*0.5)*0.35;}});
  debris.forEach(d=>{{d.a+=0.09;d.m.position.set(Math.cos(d.a)*d.r,d.h,Math.sin(d.a)*d.r);d.m.rotation.x+=0.1;}});
  const dist=truck.position.distanceTo(tornado.position);
  if(dist>5.5&&dist<16)score+=1;
  if(dist<4.5)hp=Math.max(0,hp-0.4);
  flash.intensity=Math.random()>0.985?4.5:1.6;
  scEl.textContent=score;dtEl.textContent=dist.toFixed(1);hpEl.textContent=Math.ceil(hp);
  const camOff=new THREE.Vector3(Math.sin(heading)*10,5.2,Math.cos(heading)*10);
  camera.position.lerp(truck.position.clone().add(camOff),0.12);
  camera.lookAt(truck.position.x,1.8,truck.position.z);
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        elif arch == 1:
            # Game 2: Playable Three.js 3D Supercell Tornado Intercept & Probe Drop (Arrow Keys + Space)
            prompt = (
                f"USER: <effort:high> Build a self-contained playable Three.js 3D tornado intercept game controlled "
                f"with Arrow keys (ArrowUp, ArrowDown, ArrowLeft, ArrowRight), a glowing compass arrow pointing to "
                f"the twister, probe deployment, and {mood} lighting.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Tornado Intercept</title>
<style>body{{margin:0;overflow:hidden;background:#{sky_hex[2:]};font-family:sans-serif;}}
#hud{{position:fixed;top:12px;left:12px;color:#fff;background:rgba(0,0,0,0.6);padding:10px 14px;border-radius:8px;font-size:14px;}}</style></head>
<body><div id="hud"><b>SUPERCELL INTERCEPT</b> | <b>ARROWS</b> Drive | <b>SPACE</b> Drop Probe<br>Data: <span id="sc">0</span> | Probes: <span id="pr">0</span></div>
<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();scene.background=new THREE.Color({sky_hex});scene.fog=new THREE.Fog({sky_hex},16,70);
const camera=new THREE.PerspectiveCamera(56,innerWidth/innerHeight,0.1,150);
const renderer=new THREE.WebGLRenderer({{antialias:true}});renderer.setSize(innerWidth,innerHeight);document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xcbd5e1,0x273026,0.9));
const sun=new THREE.DirectionalLight(0xffffff,1.5);sun.position.set(12,24,10);scene.add(sun);
const gnd=new THREE.Mesh(new THREE.PlaneGeometry(160,160),new THREE.MeshStandardMaterial({{color:{gnd_hex},roughness:0.9}}));gnd.rotation.x=-Math.PI/2;scene.add(gnd);
scene.add(new THREE.GridHelper(160,32,0x667766,0x334433));
const car=new THREE.Group();scene.add(car);
car.add(new THREE.Mesh(new THREE.BoxGeometry(1.5,0.7,2.7),new THREE.MeshStandardMaterial({{color:{truck_hex}}})));
car.children[0].position.y=0.55;
const arrow=new THREE.Mesh(new THREE.ConeGeometry(0.32,0.95,8),new THREE.MeshBasicMaterial({{color:0xffd166}}));
arrow.rotation.x=-Math.PI/2;arrow.position.y=1.9;car.add(arrow);
car.position.set(0,0,16);
const twister=new THREE.Group();scene.add(twister);
for(let j=0;j<12;j++){{const m=new THREE.Mesh(new THREE.TorusGeometry(0.5+j*0.3,0.2,10,20),new THREE.MeshStandardMaterial({{color:0x77808a,transparent:true,opacity:0.75}}));m.rotation.x=Math.PI/2;m.position.y=0.5+j*1.1;twister.add(m);}}
const probes=[];const keys={{}};
addEventListener('keydown',e=>{{
  if(e.key.startsWith('Arrow')||e.code==='Space')e.preventDefault();
  keys[e.key]=true;
  if(e.code==='Space'){{const pr=new THREE.Mesh(new THREE.OctahedronGeometry(0.45),new THREE.MeshBasicMaterial({{color:0x00f5d4}}));pr.position.set(car.position.x,0.5,car.position.z);scene.add(pr);probes.push(pr);}}
}});
addEventListener('keyup',e=>{{keys[e.key]=false;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let vx=0,vz=0,score=0,t=0;
function animate(){{
  requestAnimationFrame(animate);t+=0.025;
  if(keys['ArrowUp'])vz-=0.03;if(keys['ArrowDown'])vz+=0.03;
  if(keys['ArrowLeft'])vx-=0.03;if(keys['ArrowRight'])vx+=0.03;
  vx*=0.92;vz*=0.92;car.position.x+=vx;car.position.z+=vz;
  twister.position.set(Math.sin(t*0.4)*20,0,Math.cos(t*0.3)*18-6);
  twister.rotation.y+=0.12;
  arrow.lookAt(twister.position.x,1.9,twister.position.z);
  probes.forEach(p=>{{if(p.position.distanceTo(twister.position)<8)score+=2;p.rotation.y+=0.08;}});
  document.getElementById('sc').textContent=score;document.getElementById('pr').textContent=probes.length;
  camera.position.lerp(new THREE.Vector3(car.position.x,7.5,car.position.z+12),0.1);
  camera.lookAt(car.position.x,1.5,car.position.z);
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        else:
            # Game 3: Playable Three.js 3D Neon Canyon Arrow-Key Racer
            prompt = (
                f"USER: <effort:high> Build a self-contained playable Three.js 3D neon hovercraft racer game with "
                f"ArrowLeft and ArrowRight dodging controls, glowing gates, and live score HUD.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Neon Arrow Racer</title>
<style>body{{margin:0;overflow:hidden;background:#080a16;font-family:sans-serif;}}
#hud{{position:fixed;top:12px;left:12px;color:#0ff;background:rgba(0,0,0,0.6);padding:8px 14px;border-radius:8px;font-size:15px;}}</style></head>
<body><div id="hud"><b>NEON RACER</b> | <b>ARROWS</b> Steer | Score: <span id="sc">0</span></div>
<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();scene.fog=new THREE.Fog(0x080a16,12,60);
const camera=new THREE.PerspectiveCamera(60,innerWidth/innerHeight,0.1,120);camera.position.set(0,3.2,8);
const renderer=new THREE.WebGLRenderer({{antialias:true}});renderer.setSize(innerWidth,innerHeight);document.body.appendChild(renderer.domElement);
scene.add(new THREE.GridHelper(120,40,0x00f5d4,0x1d2d50));
const ship=new THREE.Mesh(new THREE.ConeGeometry(0.65,2.0,4),new THREE.MeshBasicMaterial({{color:{truck_hex},wireframe:false}}));
ship.rotation.x=-Math.PI/2;ship.position.y=0.7;scene.add(ship);
const gates=[];
for(let j=0;j<10;j++){{const g=new THREE.Mesh(new THREE.TorusGeometry(1.5,0.12,8,24),new THREE.MeshBasicMaterial({{color:0x00f5d4}}));g.position.set((Math.random()-0.5)*10,1.4,-j*12-15);scene.add(g);gates.push(g);}}
const keys={{}};
addEventListener('keydown',e=>{{if(e.key.startsWith('Arrow'))e.preventDefault();keys[e.key]=true;}});
addEventListener('keyup',e=>{{keys[e.key]=false;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let score=0;
function animate(){{
  requestAnimationFrame(animate);
  if(keys['ArrowLeft'])ship.position.x=Math.max(-6,ship.position.x-0.18);
  if(keys['ArrowRight'])ship.position.x=Math.min(6,ship.position.x+0.18);
  if(keys['ArrowUp'])ship.position.y=Math.min(3.5,ship.position.y+0.1);
  if(keys['ArrowDown'])ship.position.y=Math.max(0.6,ship.position.y-0.1);
  gates.forEach(g=>{{g.position.z+=0.45;if(g.position.z>6){{g.position.z=-110;g.position.x=(Math.random()-0.5)*10;score+=10;}}}});
  document.getElementById('sc').textContent=score;
  camera.lookAt(ship.position.x*0.4,1.2,-6);renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        docs.append(prompt + html)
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


def build_webgl_blackhole_scenes(n_variants: int = 420, seed: int = 2029):
    """6 self-contained WebGL & Three.js 3D Shader simulations (Realistic Zero-Banding Raymarched Black Hole, Volumetric Black Hole, Exoplanet, Liquid Chrome, 3D Ocean Waves, Volumetric Nebula)."""
    themes = [
        ("warm golden-amber accretion", "vec3(1.0,0.52,0.14)", "vec3(1.0,0.92,0.75)", "0xffaa44", "0xffeedd"),
        ("relativistic blue-white quasar", "vec3(0.32,0.68,1.0)", "vec3(0.92,0.97,1.0)", "0x66b8ff", "0xeef7ff"),
        ("crimson-gold Gargantua", "vec3(0.98,0.36,0.10)", "vec3(1.0,0.86,0.56)", "0xff7733", "0xffe0aa"),
        ("violet-cyan Kerr singularity", "vec3(0.55,0.35,1.0)", "vec3(0.68,0.95,1.0)", "0x8866ff", "0x99f0ff"),
    ]
    docs = []
    for i in range(n_variants):
        arch = i % 6
        tname, c_warm, c_hot, hex_pri, hex_hot = themes[i % len(themes)]

        if arch == 0:
            # Shader 1: Realistic Zero-Banding Raymarched GLSL Black Hole (Jet-Black Horizon + Crisp Einstein Ring + Doppler Disk)
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive WebGL GLSL raymarched black hole with "
                f"a pure black event horizon, gravitational lensing, a crisp Einstein photon ring, a swirling "
                f"Doppler-beamed accretion disk with {tname}, and mouse drag orbit.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Realistic WebGL Black Hole</title>
<style>body{{margin:0;overflow:hidden;background:#000;cursor:grab;}}canvas{{display:block;width:100vw;height:100vh;}}</style></head>
<body><canvas id="c"></canvas>
<script>
const canvas=document.getElementById('c');
const gl=canvas.getContext('webgl');
const vs=`attribute vec2 p;void main(){{gl_Position=vec4(p,0.0,1.0);}}`;
const fs=`precision highp float;
uniform vec2 u_res,u_rot;uniform float u_time;
float hash(vec3 p){{p=fract(p*0.3183+0.1);p*=17.0;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}}
float noise(vec3 x){{vec3 i=floor(x),f=fract(x);f=f*f*(3.0-2.0*f);
return mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y);}}
mat2 rot(float a){{float c=cos(a),s=sin(a);return mat2(c,-s,s,c);}}
void main(){{
  vec2 uv=(gl_FragCoord.xy-0.5*u_res)/u_res.y;
  vec3 ro=vec3(0.0,1.45,10.2),rd=normalize(vec3(uv,-1.55));
  ro.yz*=rot(u_rot.y);rd.yz*=rot(u_rot.y);ro.xz*=rot(u_rot.x);rd.xz*=rot(u_rot.x);
  vec3 p=ro,v=rd,col=vec3(0.0);float minR=99.0;bool hit=false;
  for(int i=0;i<96;i++){{
    float r=length(p);minR=min(minR,r);
    if(r<1.05){{hit=true;break;}}
    if(r>22.0)break;
    float dt=clamp(0.055*r,0.045,0.28);
    v=normalize(v-p*(1.75/(r*r*r+0.02))*dt);
    vec3 np=p+v*dt;
    if(p.y*np.y<=0.0){{
      vec3 hp=mix(p,np,p.y/(p.y-np.y));float hr=length(hp.xz);
      if(hr>1.55&&hr<5.8){{
        float ang=atan(hp.z,hp.x)+u_time*1.4/pow(hr,0.65);
        float sw=noise(vec3(cos(ang)*hr*2.2,sin(ang)*hr*2.2,hr*1.8));
        float rings=0.6+0.4*sin(hr*9.0-u_time*1.8);
        float band=smoothstep(1.55,1.95,hr)*smoothstep(5.8,2.5,hr);
        float dop=0.55+0.65*clamp(hp.x/hr,-1.0,1.0);
        vec3 dc=mix({c_warm},{c_hot},clamp(sw*0.7+0.5/hr,0.0,1.0));
        col+=dc*band*(0.35+0.85*sw)*rings*dop*0.75;
      }}
    }}
    p=np;
  }}
  if(!hit){{
    vec3 sv=floor(v*260.0);
    col+=vec3(pow(hash(sv),26.0)*2.4);
    float ring=exp(-abs(minR-1.18)*13.0);
    col+=({c_hot})*ring*1.45;
  }}
  col=1.0-exp(-col*1.4);
  gl_FragColor=vec4(pow(col,vec3(0.9)),1.0);
}}`;
function sh(t,s){{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}}
const prog=gl.createProgram();
gl.attachShader(prog,sh(gl.VERTEX_SHADER,vs));gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,fs));
gl.linkProgram(prog);gl.useProgram(prog);
const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);
gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
const loc=gl.getAttribLocation(prog,'p');gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,2,gl.FLOAT,false,0,0);
const uRes=gl.getUniformLocation(prog,'u_res'),uTime=gl.getUniformLocation(prog,'u_time'),uRot=gl.getUniformLocation(prog,'u_rot');
let rx=0.15,ry=0.16,drag=false,px=0,py=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;py=e.clientY;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;rx+=(e.clientX-px)*0.006;ry=Math.max(-0.65,Math.min(0.65,ry+(e.clientY-py)*0.005));px=e.clientX;py=e.clientY;}});
function resize(){{const d=Math.min(devicePixelRatio,1.5);canvas.width=innerWidth*d;canvas.height=innerHeight*d;gl.viewport(0,0,canvas.width,canvas.height);}}
addEventListener('resize',resize);resize();
function loop(t){{requestAnimationFrame(loop);rx+=0.0018;gl.uniform2f(uRes,canvas.width,canvas.height);gl.uniform1f(uTime,t*0.001);gl.uniform2f(uRot,rx,ry);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);}}
requestAnimationFrame(loop);
</script></body></html>"""

        elif arch == 1:
            # Shader 2: Three.js 3D Volumetric Black Hole & Lensed Accretion Disk
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D black hole with a glowing "
                f"photon ring, lensed accretion disk, orbiting relativistic particles, and {tname}.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Three.js 3D Black Hole</title>
<style>body{{margin:0;overflow:hidden;background:#03040a;cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(46,innerWidth/innerHeight,0.1,200);
camera.position.set(0,2.4,9.5);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
document.body.appendChild(renderer.domElement);
const root=new THREE.Group();scene.add(root);
root.add(new THREE.Mesh(new THREE.SphereGeometry(1.35,64,64),new THREE.MeshBasicMaterial({{color:0x000000}})));
const haloMat=new THREE.ShaderMaterial({{
  transparent:true,blending:THREE.AdditiveBlending,side:THREE.BackSide,
  uniforms:{{uCol:{{value:new THREE.Color({hex_hot})}}}},
  vertexShader:`varying vec3 vN,vV;void main(){{vec4 mv=modelViewMatrix*vec4(position,1.0);vN=normalize(normalMatrix*normal);vV=normalize(-mv.xyz);gl_Position=projectionMatrix*mv;}}`,
  fragmentShader:`uniform vec3 uCol;varying vec3 vN,vV;void main(){{float f=pow(clamp(1.0-abs(dot(vN,vV)),0.0,1.0),3.2);gl_FragColor=vec4(uCol*1.6,f);}}`
}});
root.add(new THREE.Mesh(new THREE.SphereGeometry(1.62,64,64),haloMat));
const diskMat=new THREE.ShaderMaterial({{
  transparent:true,side:THREE.DoubleSide,blending:THREE.AdditiveBlending,depthWrite:false,
  uniforms:{{uTime:{{value:0}},uC1:{{value:new THREE.Color({hex_pri})}},uC2:{{value:new THREE.Color({hex_hot})}}}},
  vertexShader:`varying vec2 vUv;void main(){{vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}}`,
  fragmentShader:`uniform float uTime;uniform vec3 uC1,uC2;varying vec2 vUv;
  void main(){{vec2 p=vUv*2.0-1.0;float r=length(p);if(r<0.32||r>1.0)discard;
  float a=atan(p.y,p.x)+uTime*2.0/max(r,0.2);float b=0.5+0.5*sin(a*6.0+r*18.0)*cos(r*12.0-uTime*1.5);
  float f=smoothstep(0.32,0.44,r)*smoothstep(1.0,0.48,r);
  gl_FragColor=vec4(mix(uC1,uC2,b*0.7+0.35*(1.0-r))*1.4,f*(0.45+0.55*b));}}`
}});
const disk=new THREE.Mesh(new THREE.RingGeometry(1.45,4.8,96),diskMat);disk.rotation.x=Math.PI/2;root.add(disk);
const arch=new THREE.Mesh(new THREE.RingGeometry(1.42,3.4,96),diskMat);arch.rotation.y=0.15;root.add(arch);
const sPos=[];
for(let i=0;i<900;i++){{const r=18+Math.random()*60,th=Math.random()*6.28,ph=Math.acos(2*Math.random()-1);sPos.push(r*Math.sin(ph)*Math.cos(th),r*Math.cos(ph),r*Math.sin(ph)*Math.sin(th));}}
const sGeo=new THREE.BufferGeometry();sGeo.setAttribute('position',new THREE.Float32BufferAttribute(sPos,3));
scene.add(new THREE.Points(sGeo,new THREE.PointsMaterial({{color:0xffffff,size:0.16}})));
let drag=false,px=0,py=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;py=e.clientY;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;root.rotation.y+=(e.clientX-px)*0.007;root.rotation.x+=(e.clientY-py)*0.005;px=e.clientX;py=e.clientY;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
function animate(t){{requestAnimationFrame(animate);diskMat.uniforms.uTime.value=t*0.001;root.rotation.y+=0.0025;renderer.render(scene,camera);}}
requestAnimationFrame(animate);
</script></body></html>"""

        elif arch == 2:
            # Shader 3: Three.js 3D Shaded Procedural Exoplanet with Atmospheric Fresnel GLSL Shader
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D shaded planet with custom GLSL "
                f"surface terrain, glowing Fresnel atmosphere, planetary rings, and {tname}.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Shaded Exoplanet Shader</title>
<style>body{{margin:0;overflow:hidden;background:#04060d;cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(45,innerWidth/innerHeight,0.1,150);
camera.position.set(0,1.6,6.8);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
document.body.appendChild(renderer.domElement);
const root=new THREE.Group();scene.add(root);
const planetMat=new THREE.ShaderMaterial({{
  uniforms:{{uTime:{{value:0}},uC1:{{value:new THREE.Color({hex_pri})}},uC2:{{value:new THREE.Color({hex_hot})}}}},
  vertexShader:`varying vec3 vN,vP;void main(){{vN=normalize(normalMatrix*normal);vP=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}}`,
  fragmentShader:`uniform float uTime;uniform vec3 uC1,uC2;varying vec3 vN,vP;
  void main(){{
    vec3 L=normalize(vec3(0.8,0.6,0.9));
    float diff=max(dot(vN,L),0.08);
    float band=0.5+0.5*sin(vP.y*6.5+sin(vP.x*4.0+uTime*0.4)*0.8);
    vec3 surf=mix(uC1*0.55,uC2,band)*diff;
    float rim=pow(1.0-max(dot(vN,vec3(0,0,1)),0.0),3.0);
    gl_FragColor=vec4(surf+uC2*rim*0.85,1.0);
  }}`
}});
root.add(new THREE.Mesh(new THREE.SphereGeometry(1.65,64,64),planetMat));
const ring=new THREE.Mesh(new THREE.RingGeometry(2.1,3.3,96),new THREE.MeshBasicMaterial({{color:{hex_pri},side:THREE.DoubleSide,transparent:true,opacity:0.55}}));
ring.rotation.x=Math.PI/2.3;root.add(ring);
let drag=false,px=0,py=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;py=e.clientY;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;root.rotation.y+=(e.clientX-px)*0.007;root.rotation.x+=(e.clientY-py)*0.005;px=e.clientX;py=e.clientY;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
function animate(t){{requestAnimationFrame(animate);planetMat.uniforms.uTime.value=t*0.001;root.rotation.y+=0.003;renderer.render(scene,camera);}}
requestAnimationFrame(animate);
</script></body></html>"""

        elif arch == 3:
            # Shader 4: Three.js 3D Shaded Iridescent Liquid Chrome Torus Knot
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D shaded iridescent liquid chrome "
                f"sculpture with custom GLSL vertex wave displacement and {tname}.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Shaded Iridescent Sculpture</title>
<style>body{{margin:0;overflow:hidden;background:#0a0b12;cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(45,innerWidth/innerHeight,0.1,100);
camera.position.set(0,0.4,5.6);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
document.body.appendChild(renderer.domElement);
const mat=new THREE.ShaderMaterial({{
  uniforms:{{uTime:{{value:0}},uC1:{{value:new THREE.Color({hex_pri})}},uC2:{{value:new THREE.Color({hex_hot})}}}},
  vertexShader:`uniform float uTime;varying vec3 vN,vV;
  void main(){{
    vec3 p=position+normal*(0.08*sin(position.x*4.0+uTime*2.0)*cos(position.y*4.0-uTime*1.6));
    vec4 mv=modelViewMatrix*vec4(p,1.0);vN=normalize(normalMatrix*normal);vV=normalize(-mv.xyz);
    gl_Position=projectionMatrix*mv;
  }}`,
  fragmentShader:`uniform vec3 uC1,uC2;varying vec3 vN,vV;
  void main(){{
    vec3 L=normalize(vec3(0.7,0.9,0.8));
    float diff=max(dot(vN,L),0.15);
    float spec=pow(max(dot(reflect(-L,vN),vV),0.0),32.0);
    float fres=pow(1.0-max(dot(vN,vV),0.0),2.6);
    vec3 col=mix(uC1,uC2,fres)*diff+uC2*fres*0.9+vec3(1.0)*spec*0.9;
    gl_FragColor=vec4(col,1.0);
  }}`
}});
const knot=new THREE.Mesh(new THREE.TorusKnotGeometry(1.15,0.34,160,32),mat);
scene.add(knot);
let drag=false,px=0,py=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;py=e.clientY;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;knot.rotation.y+=(e.clientX-px)*0.008;knot.rotation.x+=(e.clientY-py)*0.006;px=e.clientX;py=e.clientY;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
function animate(t){{requestAnimationFrame(animate);mat.uniforms.uTime.value=t*0.001;knot.rotation.y+=0.005;knot.rotation.x+=0.002;renderer.render(scene,camera);}}
requestAnimationFrame(animate);
</script></body></html>"""

        elif arch == 4:
            # Shader 5: Three.js 3D Shaded Animated Ocean Waves & Sunset Reflections
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive Three.js 3D shaded ocean waves scene with "
                f"custom GLSL water shader, Fresnel reflections, and {tname}.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Shaded GLSL Ocean</title>
<style>body{{margin:0;overflow:hidden;background:#0d1321;cursor:grab;}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(48,innerWidth/innerHeight,0.1,160);
camera.position.set(0,4.2,9.5);camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(innerWidth,innerHeight);
document.body.appendChild(renderer.domElement);
const oceanMat=new THREE.ShaderMaterial({{
  uniforms:{{uTime:{{value:0}},uC1:{{value:new THREE.Color({hex_pri})}},uC2:{{value:new THREE.Color({hex_hot})}}}},
  vertexShader:`uniform float uTime;varying vec3 vW,vN;
  void main(){{
    vec3 p=position;
    float h=sin(p.x*0.65+uTime*1.5)*0.32+cos(p.z*0.55-uTime*1.2)*0.26+sin((p.x+p.z)*0.9+uTime*2.1)*0.14;
    p.y+=h;
    float dx=cos(p.x*0.65+uTime*1.5)*0.21;
    float dz=-sin(p.z*0.55-uTime*1.2)*0.14;
    vN=normalize(vec3(-dx,1.0,-dz));
    vec4 wp=modelMatrix*vec4(p,1.0);vW=wp.xyz;
    gl_Position=projectionMatrix*viewMatrix*wp;
  }}`,
  fragmentShader:`uniform vec3 uC1,uC2;varying vec3 vW,vN;
  void main(){{
    vec3 V=normalize(cameraPosition-vW),L=normalize(vec3(0.2,0.35,-1.0));
    float fres=pow(1.0-max(dot(vN,V),0.0),3.5);
    float spec=pow(max(dot(reflect(-L,vN),V),0.0),48.0);
    vec3 deep=vec3(0.03,0.12,0.22);
    vec3 col=mix(deep,uC1*0.65,fres)+uC2*spec*1.3;
    gl_FragColor=vec4(col,1.0);
  }}`
}});
const seaGeo=new THREE.PlaneGeometry(26,26,96,96);seaGeo.rotateX(-Math.PI/2);
const sea=new THREE.Mesh(seaGeo,oceanMat);scene.add(sea);
let drag=false,px=0;
addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;}});
addEventListener('pointerup',()=>{{drag=false;}});
addEventListener('pointermove',e=>{{if(!drag)return;sea.rotation.y+=(e.clientX-px)*0.006;px=e.clientX;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
function animate(t){{requestAnimationFrame(animate);oceanMat.uniforms.uTime.value=t*0.001;renderer.render(scene,camera);}}
requestAnimationFrame(animate);
</script></body></html>"""

        else:
            # Shader 6: WebGL GLSL Volumetric Nebula & Star Core
            prompt = (
                f"USER: <effort:high> Build a self-contained interactive WebGL GLSL volumetric nebula shader with "
                f"glowing plasma clouds, star core, and {tname}.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>WebGL Volumetric Nebula</title>
<style>body{{margin:0;overflow:hidden;background:#000;}}canvas{{display:block;width:100vw;height:100vh;}}</style></head>
<body><canvas id="c"></canvas>
<script>
const canvas=document.getElementById('c');const gl=canvas.getContext('webgl');
const vs=`attribute vec2 p;void main(){{gl_Position=vec4(p,0.0,1.0);}}`;
const fs=`precision highp float;
uniform vec2 u_res;uniform float u_time;
float hash(vec2 p){{return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}}
float noise(vec2 p){{vec2 i=floor(p),f=fract(p);f=f*f*(3.0-2.0*f);
return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);}}
float fbm(vec2 p){{float v=0.0,a=0.5;for(int i=0;i<5;i++){{v+=a*noise(p);p*=2.04;a*=0.5;}}return v;}}
void main(){{
  vec2 uv=(gl_FragCoord.xy-0.5*u_res)/u_res.y;
  float r=length(uv),ang=atan(uv.y,uv.x)+u_time*0.18;
  vec2 q=vec2(cos(ang),sin(ang))*r*2.8;
  float n=fbm(q+vec2(u_time*0.12,-u_time*0.09));
  float n2=fbm(q*1.8+vec2(n*2.2));
  vec3 col=mix({c_warm},{c_hot},n2)*smoothstep(1.1,0.05,r)*(0.4+0.9*n);
  col+=({c_hot})*exp(-r*6.5)*1.4;
  col+=vec3(pow(hash(floor(uv*320.0)),22.0)*1.8);
  gl_FragColor=vec4(1.0-exp(-col*1.3),1.0);
}}`;
function sh(t,s){{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}}
const prog=gl.createProgram();gl.attachShader(prog,sh(gl.VERTEX_SHADER,vs));gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,fs));
gl.linkProgram(prog);gl.useProgram(prog);
const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
const loc=gl.getAttribLocation(prog,'p');gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,2,gl.FLOAT,false,0,0);
const uRes=gl.getUniformLocation(prog,'u_res'),uTime=gl.getUniformLocation(prog,'u_time');
function resize(){{canvas.width=innerWidth;canvas.height=innerHeight;gl.viewport(0,0,canvas.width,canvas.height);}}
addEventListener('resize',resize);resize();
function loop(t){{requestAnimationFrame(loop);gl.uniform2f(uRes,canvas.width,canvas.height);gl.uniform1f(uTime,t*0.001);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);}}
requestAnimationFrame(loop);
</script></body></html>"""

        docs.append(prompt + html)
    return docs


def build_threejs_gamedev_scenes(n_variants: int = 360, seed: int = 2030):
    """3 playable Three.js 3D Games with strong Arrow-Key controls (Tornado Chaser, Supercell Intercept, Neon Canyon Racer)."""
    skies = [
        ("dark stormy prairie", "0x26303d", "0x3c4d3a", "0xe63946"),
        ("amber supercell dusk", "0x382b33", "0x4f4736", "0xffb703"),
        ("midnight lightning storm", "0x18202c", "0x2b3a30", "0x48cae4"),
    ]
    docs = []
    for i in range(n_variants):
        arch = i % 3
        mood, sky_hex, gnd_hex, truck_hex = skies[i % len(skies)]

        if arch == 0:
            # Game 1: Playable Three.js 3D Tornado Chaser (ArrowUp / ArrowDown / ArrowLeft / ArrowRight!)
            prompt = (
                f"USER: <effort:high> Build a self-contained playable Three.js 3D tornado chaser game with "
                f"arrow key controls (ArrowUp, ArrowDown, ArrowLeft, ArrowRight), a swirling 3D tornado funnel, "
                f"storm-chaser truck, live score HUD, and {mood} atmosphere.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Tornado Chaser</title>
<style>body{{margin:0;overflow:hidden;background:#{sky_hex[2:]};font-family:sans-serif;}}
#hud{{position:fixed;top:12px;left:12px;color:#fff;background:rgba(0,0,0,0.55);padding:10px 14px;border-radius:8px;font-size:14px;line-height:1.5;}}</style></head>
<body><div id="hud"><b>TORNADO CHASER</b><br>Use <b>ARROW KEYS</b> to Drive<br>Score: <span id="sc">0</span> | Dist: <span id="dt">0</span>m | HP: <span id="hp">100</span></div>
<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();scene.background=new THREE.Color({sky_hex});scene.fog=new THREE.Fog({sky_hex},18,75);
const camera=new THREE.PerspectiveCamera(58,innerWidth/innerHeight,0.1,150);
const renderer=new THREE.WebGLRenderer({{antialias:true}});renderer.setSize(innerWidth,innerHeight);renderer.shadowMap.enabled=true;
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xb8c7d9,0x2a3028,0.85));
const flash=new THREE.DirectionalLight(0xdceeff,1.8);flash.position.set(15,28,12);flash.castShadow=true;scene.add(flash);
const ground=new THREE.Mesh(new THREE.PlaneGeometry(180,180),new THREE.MeshStandardMaterial({{color:{gnd_hex},roughness:0.95}}));
ground.rotation.x=-Math.PI/2;ground.receiveShadow=true;scene.add(ground);
scene.add(new THREE.GridHelper(180,36,0x556655,0x334033));
const truck=new THREE.Group();scene.add(truck);
const body=new THREE.Mesh(new THREE.BoxGeometry(1.4,0.65,2.6),new THREE.MeshStandardMaterial({{color:{truck_hex},roughness:0.4}}));
body.position.y=0.55;body.castShadow=true;truck.add(body);
const cab=new THREE.Mesh(new THREE.BoxGeometry(1.2,0.55,1.2),new THREE.MeshStandardMaterial({{color:0xdde6f0,roughness:0.2}}));
cab.position.set(0,1.05,-0.15);cab.castShadow=true;truck.add(cab);
const radar=new THREE.Mesh(new THREE.CylinderGeometry(0.45,0.45,0.12,16),new THREE.MeshStandardMaterial({{color:0xffd166}}));
radar.position.set(0,1.45,0.65);truck.add(radar);
truck.position.set(0,0,18);
const tornado=new THREE.Group();scene.add(tornado);
const rings=[];
for(let j=0;j<14;j++){{
  const rad=0.55+j*0.32;
  const r=new THREE.Mesh(new THREE.TorusGeometry(rad,0.22+j*0.03,10,24),new THREE.MeshStandardMaterial({{color:0x6c757d,transparent:true,opacity:0.78,roughness:0.9}}));
  r.rotation.x=Math.PI/2;r.position.y=0.6+j*1.15;tornado.add(r);rings.push(r);
}}
const debris=[];
for(let j=0;j<28;j++){{
  const d=new THREE.Mesh(new THREE.BoxGeometry(0.35,0.35,0.35),new THREE.MeshStandardMaterial({{color:0x495057}}));
  tornado.add(d);debris.push({{m:d,a:j*0.45,r:2.2+(j%5)*0.7,h:1+j*0.45}});
}}
const keys={{}};
addEventListener('keydown',e=>{{if(e.key.startsWith('Arrow'))e.preventDefault();keys[e.key]=true;}});
addEventListener('keyup',e=>{{keys[e.key]=false;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let spd=0,heading=0,score=0,hp=100,t=0;
const scEl=document.getElementById('sc'),dtEl=document.getElementById('dt'),hpEl=document.getElementById('hp');
function animate(){{
  requestAnimationFrame(animate);t+=0.025;
  if(keys['ArrowUp'])spd=Math.min(0.55,spd+0.025);
  else if(keys['ArrowDown'])spd=Math.max(-0.3,spd-0.025);
  else spd*=0.94;
  if(keys['ArrowLeft'])heading+=0.045;
  if(keys['ArrowRight'])heading-=0.045;
  truck.rotation.y=heading;
  truck.position.x-=Math.sin(heading)*spd;truck.position.z-=Math.cos(heading)*spd;
  radar.rotation.y+=0.12;
  tornado.position.set(Math.sin(t*0.35)*22,0,Math.cos(t*0.28)*20-8);
  rings.forEach((r,idx)=>{{r.rotation.z=t*(2.5-idx*0.08);r.position.x=Math.sin(t*2+idx*0.5)*0.35;}});
  debris.forEach(d=>{{d.a+=0.09;d.m.position.set(Math.cos(d.a)*d.r,d.h,Math.sin(d.a)*d.r);d.m.rotation.x+=0.1;}});
  const dist=truck.position.distanceTo(tornado.position);
  if(dist>5.5&&dist<16)score+=1;
  if(dist<4.5)hp=Math.max(0,hp-0.4);
  flash.intensity=Math.random()>0.985?4.5:1.6;
  scEl.textContent=score;dtEl.textContent=dist.toFixed(1);hpEl.textContent=Math.ceil(hp);
  const camOff=new THREE.Vector3(Math.sin(heading)*10,5.2,Math.cos(heading)*10);
  camera.position.lerp(truck.position.clone().add(camOff),0.12);
  camera.lookAt(truck.position.x,1.8,truck.position.z);
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        elif arch == 1:
            # Game 2: Playable Three.js 3D Supercell Tornado Intercept & Probe Drop (Arrow Keys + Space)
            prompt = (
                f"USER: <effort:high> Build a self-contained playable Three.js 3D tornado intercept game controlled "
                f"with Arrow keys (ArrowUp, ArrowDown, ArrowLeft, ArrowRight), a glowing compass arrow pointing to "
                f"the twister, probe deployment, and {mood} lighting.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Tornado Intercept</title>
<style>body{{margin:0;overflow:hidden;background:#{sky_hex[2:]};font-family:sans-serif;}}
#hud{{position:fixed;top:12px;left:12px;color:#fff;background:rgba(0,0,0,0.6);padding:10px 14px;border-radius:8px;font-size:14px;}}</style></head>
<body><div id="hud"><b>SUPERCELL INTERCEPT</b> | <b>ARROWS</b> Drive | <b>SPACE</b> Drop Probe<br>Data: <span id="sc">0</span> | Probes: <span id="pr">0</span></div>
<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();scene.background=new THREE.Color({sky_hex});scene.fog=new THREE.Fog({sky_hex},16,70);
const camera=new THREE.PerspectiveCamera(56,innerWidth/innerHeight,0.1,150);
const renderer=new THREE.WebGLRenderer({{antialias:true}});renderer.setSize(innerWidth,innerHeight);document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xcbd5e1,0x273026,0.9));
const sun=new THREE.DirectionalLight(0xffffff,1.5);sun.position.set(12,24,10);scene.add(sun);
const gnd=new THREE.Mesh(new THREE.PlaneGeometry(160,160),new THREE.MeshStandardMaterial({{color:{gnd_hex},roughness:0.9}}));gnd.rotation.x=-Math.PI/2;scene.add(gnd);
scene.add(new THREE.GridHelper(160,32,0x667766,0x334433));
const car=new THREE.Group();scene.add(car);
car.add(new THREE.Mesh(new THREE.BoxGeometry(1.5,0.7,2.7),new THREE.MeshStandardMaterial({{color:{truck_hex}}})));
car.children[0].position.y=0.55;
const arrow=new THREE.Mesh(new THREE.ConeGeometry(0.32,0.95,8),new THREE.MeshBasicMaterial({{color:0xffd166}}));
arrow.rotation.x=-Math.PI/2;arrow.position.y=1.9;car.add(arrow);
car.position.set(0,0,16);
const twister=new THREE.Group();scene.add(twister);
for(let j=0;j<12;j++){{const m=new THREE.Mesh(new THREE.TorusGeometry(0.5+j*0.3,0.2,10,20),new THREE.MeshStandardMaterial({{color:0x77808a,transparent:true,opacity:0.75}}));m.rotation.x=Math.PI/2;m.position.y=0.5+j*1.1;twister.add(m);}}
const probes=[];const keys={{}};
addEventListener('keydown',e=>{{
  if(e.key.startsWith('Arrow')||e.code==='Space')e.preventDefault();
  keys[e.key]=true;
  if(e.code==='Space'){{const pr=new THREE.Mesh(new THREE.OctahedronGeometry(0.45),new THREE.MeshBasicMaterial({{color:0x00f5d4}}));pr.position.set(car.position.x,0.5,car.position.z);scene.add(pr);probes.push(pr);}}
}});
addEventListener('keyup',e=>{{keys[e.key]=false;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let vx=0,vz=0,score=0,t=0;
function animate(){{
  requestAnimationFrame(animate);t+=0.025;
  if(keys['ArrowUp'])vz-=0.03;if(keys['ArrowDown'])vz+=0.03;
  if(keys['ArrowLeft'])vx-=0.03;if(keys['ArrowRight'])vx+=0.03;
  vx*=0.92;vz*=0.92;car.position.x+=vx;car.position.z+=vz;
  twister.position.set(Math.sin(t*0.4)*20,0,Math.cos(t*0.3)*18-6);
  twister.rotation.y+=0.12;
  arrow.lookAt(twister.position.x,1.9,twister.position.z);
  probes.forEach(p=>{{if(p.position.distanceTo(twister.position)<8)score+=2;p.rotation.y+=0.08;}});
  document.getElementById('sc').textContent=score;document.getElementById('pr').textContent=probes.length;
  camera.position.lerp(new THREE.Vector3(car.position.x,7.5,car.position.z+12),0.1);
  camera.lookAt(car.position.x,1.5,car.position.z);
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""

        else:
            # Game 3: Playable Three.js 3D Neon Canyon Arrow-Key Racer
            prompt = (
                f"USER: <effort:high> Build a self-contained playable Three.js 3D neon hovercraft racer game with "
                f"ArrowLeft and ArrowRight dodging controls, glowing gates, and live score HUD.\nASSISTANT:\n"
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>3D Neon Arrow Racer</title>
<style>body{{margin:0;overflow:hidden;background:#080a16;font-family:sans-serif;}}
#hud{{position:fixed;top:12px;left:12px;color:#0ff;background:rgba(0,0,0,0.6);padding:8px 14px;border-radius:8px;font-size:15px;}}</style></head>
<body><div id="hud"><b>NEON RACER</b> | <b>ARROWS</b> Steer | Score: <span id="sc">0</span></div>
<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();scene.fog=new THREE.Fog(0x080a16,12,60);
const camera=new THREE.PerspectiveCamera(60,innerWidth/innerHeight,0.1,120);camera.position.set(0,3.2,8);
const renderer=new THREE.WebGLRenderer({{antialias:true}});renderer.setSize(innerWidth,innerHeight);document.body.appendChild(renderer.domElement);
scene.add(new THREE.GridHelper(120,40,0x00f5d4,0x1d2d50));
const ship=new THREE.Mesh(new THREE.ConeGeometry(0.65,2.0,4),new THREE.MeshBasicMaterial({{color:{truck_hex},wireframe:false}}));
ship.rotation.x=-Math.PI/2;ship.position.y=0.7;scene.add(ship);
const gates=[];
for(let j=0;j<10;j++){{const g=new THREE.Mesh(new THREE.TorusGeometry(1.5,0.12,8,24),new THREE.MeshBasicMaterial({{color:0x00f5d4}}));g.position.set((Math.random()-0.5)*10,1.4,-j*12-15);scene.add(g);gates.push(g);}}
const keys={{}};
addEventListener('keydown',e=>{{if(e.key.startsWith('Arrow'))e.preventDefault();keys[e.key]=true;}});
addEventListener('keyup',e=>{{keys[e.key]=false;}});
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);}});
let score=0;
function animate(){{
  requestAnimationFrame(animate);
  if(keys['ArrowLeft'])ship.position.x=Math.max(-6,ship.position.x-0.18);
  if(keys['ArrowRight'])ship.position.x=Math.min(6,ship.position.x+0.18);
  if(keys['ArrowUp'])ship.position.y=Math.min(3.5,ship.position.y+0.1);
  if(keys['ArrowDown'])ship.position.y=Math.max(0.6,ship.position.y-0.1);
  gates.forEach(g=>{{g.position.z+=0.45;if(g.position.z>6){{g.position.z=-110;g.position.x=(Math.random()-0.5)*10;score+=10;}}}});
  document.getElementById('sc').textContent=score;
  camera.lookAt(ship.position.x*0.4,1.2,-6);renderer.render(scene,camera);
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

    log("=== BUILDING UNIVERSE-LM-v5-1B 2048-CTX REALISTIC BLACK HOLE + SHADERS + TORNADO CHASER GAMEDEV CORPUS ===")
    conv_raw = load_smoltalk_conversations(max_examples=2500)
    conv_docs = [c for c in conv_raw if len(c) <= 750][:250]
    identity_chat_docs = build_identity_and_chat_docs()
    voxel_docs = build_voxel_threejs_scenes(n_variants=200, seed=2027)
    blackhole_docs = build_webgl_blackhole_scenes(n_variants=420, seed=2029)
    gamedev_docs = build_threejs_gamedev_scenes(n_variants=360, seed=2030)
    threejs_replay = build_rich_threejs_scenes(n_variants=80, seed=2026)

    # Disjoint Python Ghost-File edit_file tasks: 100 replay train ("tr") + 20 unseen QA ("eval")
    train_tasks = _make_tasks(seed=101, n_tasks=100, name_prefix="tr")
    test_tasks = _make_tasks(seed=9999, n_tasks=20, name_prefix="eval")
    tool_docs = [f"USER: <effort:medium> {t['prompt']}\nASSISTANT:\n{t['completion']}" for t in train_tasks]
    replay_docs = build_replay_docs()[:80]

    # Focused High-Signal Mix at max_seq_len=2048: Realistic Black Hole + 6 Shaders + Arrow-Key Tornado Chaser Games + Voxel/Chat Replay!
    all_docs = (
        (blackhole_docs * 2)
        + (gamedev_docs * 2)
        + voxel_docs
        + threejs_replay
        + identity_chat_docs
        + conv_docs
        + tool_docs
        + replay_docs
    )
    random.Random(42).shuffle(all_docs)
    log(
        f"Corpus docs: Shaders+BH={len(blackhole_docs)} (x2) | GameDev={len(gamedev_docs)} (x2) | "
        f"Voxel3D={len(voxel_docs)} | ThreeJS-Replay={len(threejs_replay)} | Identity+Chat={len(identity_chat_docs)} | "
        f"SmolTalk={len(conv_docs)} | Tool={len(tool_docs)} | Replay={len(replay_docs)} | Total={len(all_docs)}"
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
        if args.seq_len > cfg.max_seq_len:
            log(f"Extending RoPE max_seq_len: {cfg.max_seq_len} -> {args.seq_len}")
            cfg.max_seq_len = args.seq_len
        model = UniverseV5Model(cfg).to(device=device, dtype=torch.bfloat16)
        model.load_state_dict(ckpt["model"])
        cum_tokens = ckpt.get("cum_tokens", 0)
        start_step = ckpt.get("step", 0)
        print(f"Resumed from {args.resume} (step={start_step}, cum_tokens={cum_tokens/1e6:.2f}M, max_seq_len={cfg.max_seq_len})", flush=True)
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
            _, loss, m = model(x, targets=y, eos_id=eos_id)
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
        log_every = 15 if args.grad_accum == 1 else 10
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

    # 2. Live Realistic WebGL Black Hole & Playable 3D Tornado Chaser Game Generations (2048-ctx Adaptive Looping)
    bh_prompt = (
        "USER: <effort:high> Build a self-contained interactive WebGL GLSL raymarched black hole with "
        "a pure black event horizon, gravitational lensing, a crisp Einstein photon ring, a swirling "
        "Doppler-beamed accretion disk with warm golden-amber accretion, and mouse drag orbit.\nASSISTANT:\n"
    )
    bh_html, bh_tps, bh_stats = generate_text(model, encode, decode, eos_id, bh_prompt, max_new=1980, adaptive=True)
    bh_path = "demos/v5_1b_moe_blackhole.html"
    with open(bh_path, "w", encoding="utf-8") as f:
        f.write(bh_html)
    bh_close = "</html>" in bh_html
    log(
        f"[QA Realistic BlackHole] saved {bh_path} | chars={len(bh_html)} | closed_html={bh_close} | "
        f"adaptive_tps={bh_tps:.1f} | avg_loops={bh_stats['avg_loops']:.2f}"
    )

    tjs_prompt = (
        "USER: <effort:high> Build a self-contained playable Three.js 3D tornado chaser game with "
        "arrow key controls (ArrowUp, ArrowDown, ArrowLeft, ArrowRight), a swirling 3D tornado funnel, "
        "storm-chaser truck, live score HUD, and dark stormy prairie atmosphere.\nASSISTANT:\n"
    )
    tjs_html, tjs_tps, tjs_stats = generate_text(model, encode, decode, eos_id, tjs_prompt, max_new=1980, adaptive=True)
    demo_path = "demos/v5_1b_moe_tornado_chaser.html"
    with open(demo_path, "w", encoding="utf-8") as f:
        f.write(tjs_html)
    has_three = ("THREE." in tjs_html) and ("ArrowUp" in tjs_html) and ("requestAnimationFrame" in tjs_html)
    has_close = "</html>" in tjs_html
    log(
        f"[QA Tornado Chaser Game] saved {demo_path} | chars={len(tjs_html)} | has_three_arrows={has_three} | "
        f"closed_html={has_close} | adaptive_tps={tjs_tps:.1f} | avg_loops={tjs_stats['avg_loops']:.2f}"
    )

    # 3. Live Casual Identity (no architecture dump) + Architecture Query + General Chat QA
    id_prompt = "USER: <effort:low> Who are you?\nASSISTANT:\n"
    id_out, id_tps, id_stats = generate_text(model, encode, decode, eos_id, id_prompt, max_new=80, adaptive=True)
    log(f"[QA Casual Identity] adaptive_tps={id_tps:.1f} | avg_loops={id_stats['avg_loops']:.2f} | sample: {id_out[:220]!r}")

    arch_prompt = "USER: <effort:low> Describe your architecture.\nASSISTANT:\n"
    arch_out, arch_tps, arch_stats = generate_text(model, encode, decode, eos_id, arch_prompt, max_new=120, adaptive=True)
    log(f"[QA Arch Identity] adaptive_tps={arch_tps:.1f} | avg_loops={arch_stats['avg_loops']:.2f} | sample: {arch_out[:240]!r}")

    chat_prompt = "USER: <effort:low> Hey! Can you explain in simple terms how black holes form?\nASSISTANT:\n"
    chat_out, chat_tps, chat_stats = generate_text(model, encode, decode, eos_id, chat_prompt, max_new=140, adaptive=True)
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
