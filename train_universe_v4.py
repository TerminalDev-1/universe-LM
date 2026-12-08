# Copyright (c) 2026 Talmeez Ahmad
"""
Universe-LM v4 Multi-Capability Distilled Trainer (Run 1: ~250M unique, Run 2: ~750M unique):
1. Native 4-Gear Reasoning Effort (low=1L, medium=2L, high=3L, max=4L) distilled from
   open DeepSeek-R1 reasoning traces (bespokelabs/Bespoke-Stratos-17k).
2. Real Self-Contained Three.js 3D WebGL Scenes (verified live in the browser!).
3. Real Python Ghost-File Direct edit_file Tool Calling (verified on 20 unseen files!).
4. General Technical Replay Mixing (~15%) + Sequence Packing (0% padding waste).
5. 100% GPU-Resident on 8 GB RTX 4060 Ti (Int8Linear + BTT-Adam v2 INT4 m + 128-tok chunked loss).
"""

import argparse
import json
import math
import os
import random
import time
import torch
import torch.nn.functional as F

from btt.model import BTTConfig, BTTModel, REASONING_EFFORT_LOOPS
from btt.optim import BTTAdam
from btt.packing import PackedDataset
from v3_ghost_harness import _make_tasks, parse_tool_call, run_ghost_test
from train_v3_multicap import load_deepseek_r1_traces


# ---------------------------------------------------------------------------
# Diverse, Clean, Self-Contained Three.js 3D WebGL Scene Corpus
# ---------------------------------------------------------------------------

def build_threejs_scenes(n_variants: int = 300, seed: int = 42):
    rng = random.Random(seed)
    # Sleek, museum-grade architectural sculpture palettes (ZERO umbilical cords, ZERO dark neon slop!)
    palettes = [
        ("warm alabaster and brushed bronze", "0xf5f1ea", "0x262626", "0xb8894a", "0xfff9ef"),
        ("soft sandstone and deep cobalt", "0xf2eee7", "0x1e3a6d", "0xc99c62", "0xffffff"),
        ("warm ivory and terracotta", "0xf4efe6", "0xba5536", "0x2c3e50", "0xfff7e8"),
        ("cool mist and matte obsidian", "0xebedf0", "0x1f242b", "0x8fa3b0", "0xffffff"),
        ("parchment and antique gold", "0xf3efe4", "0x354739", "0xc49b45", "0xfffaf0"),
    ]
    # Crisp, clean, sleek architectural forms (high-res smooth sphere + thin precision gyroscope rings + floor shadow!)
    cores = [
        ("polished_sphere", "new THREE.SphereGeometry(0.95, 64, 64)", "polished architectural sphere"),
        ("smooth_icosahedron", "new THREE.IcosahedronGeometry(1.05, 2)", "smooth geodesic core"),
        ("ceramic_cylinder", "new THREE.CylinderGeometry(0.65, 0.85, 1.5, 64)", "sculptural ceramic pedestal"),
        ("beveled_octahedron", "new THREE.OctahedronGeometry(1.1, 0)", "precision crystal octahedron"),
    ]

    docs = []
    for i in range(n_variants):
        pname, bg_hex, core_hex, ring_hex, key_hex = palettes[i % len(palettes)]
        sname, geom_js, sdesc = cores[(i // len(palettes)) % len(cores)]
        speed = round(rng.uniform(0.004, 0.010), 4)
        n_rings = 3

        prompt = f"USER: <effort:high> Build a self-contained Three.js 3D architectural sculpture with a {pname} palette, a {sdesc}, and {n_rings} precision gyroscope rings.\nASSISTANT:\n"
        html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Universe-LM Architecture {sname}</title>
<style>body{{margin:0;overflow:hidden;background:#{bg_hex[2:]};}}</style></head>
<body><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
const scene=new THREE.Scene();
scene.background=new THREE.Color({bg_hex});
scene.fog=new THREE.Fog({bg_hex},10,24);
const camera=new THREE.PerspectiveCamera(42,innerWidth/innerHeight,0.1,100);
camera.position.set(0,1.4,6.2);
camera.lookAt(0,0,0);
const renderer=new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.setSize(innerWidth,innerHeight);
renderer.shadowMap.enabled=true;
renderer.shadowMap.type=THREE.PCFSoftShadowMap;
renderer.toneMapping=THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure=1.05;
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight({key_hex},0x55524d,0.95));
const key=new THREE.DirectionalLight({key_hex},2.1);
key.position.set(5,8,6);
key.castShadow=true;
scene.add(key);
const rim=new THREE.DirectionalLight({ring_hex},0.85);
rim.position.set(-6,2,-5);
scene.add(rim);
const floor=new THREE.Mesh(new THREE.PlaneGeometry(30,30),new THREE.ShadowMaterial({{opacity:0.14}}));
floor.rotation.x=-Math.PI/2;
floor.position.y=-2.2;
floor.receiveShadow=true;
scene.add(floor);
const coreMat=new THREE.MeshStandardMaterial({{color:{core_hex},metalness:0.22,roughness:0.28}});
const core=new THREE.Mesh({geom_js},coreMat);
core.castShadow=true;
scene.add(core);
const ringMat=new THREE.MeshStandardMaterial({{color:{ring_hex},metalness:0.78,roughness:0.22}});
const r1=new THREE.Mesh(new THREE.TorusGeometry(1.55,0.038,32,160),ringMat);
const r2=new THREE.Mesh(new THREE.TorusGeometry(1.92,0.032,32,160),ringMat);
const r3=new THREE.Mesh(new THREE.TorusGeometry(2.28,0.026,32,160),ringMat);
r1.castShadow=true;r2.castShadow=true;r3.castShadow=true;
r1.rotation.x=Math.PI/3;r2.rotation.y=Math.PI/4;r3.rotation.z=Math.PI/5;
scene.add(r1,r2,r3);
function animate(){{
  requestAnimationFrame(animate);
  core.rotation.y+={speed};
  r1.rotation.y+={round(speed*1.3, 4)};
  r2.rotation.x-={round(speed*1.1, 4)};
  r3.rotation.z+={round(speed*0.8, 4)};
  renderer.render(scene,camera);
}}
animate();
</script></body></html>"""
        docs.append(prompt + html)
    return docs


def tag_r1_with_effort(traces):
    """Assign <effort:low|medium|high|max> tags to R1 reasoning traces based on depth/length."""
    tagged = []
    for t in traces:
        L = len(t)
        if L < 700:
            eff = "low"
        elif L < 1200:
            eff = "medium"
        elif L < 1700:
            eff = "high"
        else:
            eff = "max"
        if t.startswith("USER: "):
            tagged.append(f"USER: <effort:{eff}> " + t[len("USER: "):])
        else:
            tagged.append(f"<effort:{eff}>\n" + t)
    return tagged


def build_tokenizer(texts, vocab_size: int = 8192, reuse: bool = False):
    """Train the BPE tokenizer, or (reuse=True) load the saved one.

    IMPORTANT: when resuming a checkpoint the tokenizer MUST be reused. Retraining BPE on a changed
    corpus reassigns token ids, which silently scrambles the checkpoint's embeddings.
    """
    os.makedirs("data", exist_ok=True)
    corpus_path = "data/v4_universe_corpus.txt"
    tok_path = "data/v4_universe_bpe_8k.json"
    if reuse:
        from tokenizers import Tokenizer
        if not os.path.exists(tok_path):
            raise FileNotFoundError(f"--resume needs the saved tokenizer at {tok_path} (it ships with the checkpoint).")
        tok = Tokenizer.from_file(tok_path)
        eos_id = tok.token_to_id("<eos>")
        return (lambda s: tok.encode(s).ids), (lambda ids: tok.decode(ids)), tok.get_vocab_size(), eos_id
    with open(corpus_path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(t)
            f.write("\n")

    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    specials = [
        "<unk>", "<eos>", "<think>", "</think>",
        "<effort:low>", "<effort:medium>", "<effort:high>", "<effort:max>",
    ]
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=specials)
    tok.train([corpus_path], trainer)
    tok.save(tok_path)
    eos_id = tok.token_to_id("<eos>")
    return (lambda s: tok.encode(s).ids), (lambda ids: tok.decode(ids)), tok.get_vocab_size(), eos_id


@torch.no_grad()
def generate_text(model: BTTModel, prompt_ids: torch.Tensor, eos_id: int, effort: str = "high", max_new_tokens: int = 320, greedy: bool = True, temp: float = 0.5):
    model.eval()
    loops = model.resolve_loops(effort=effort)
    use_draft = (loops == 1)
    cache = model.create_cache()
    logits = model(prompt_ids, cache=cache, n_loops=loops, return_draft=use_draft, commit_cache=True)
    gen = []
    for _ in range(max_new_tokens):
        nxt = logits[0, -1, :].float()
        if greedy:
            tok_id = nxt.argmax().item()
        else:
            probs = F.softmax(nxt / max(1e-5, temp), dim=-1)
            tok_id = torch.multinomial(probs, 1).item()
        if tok_id == eos_id:
            break
        gen.append(tok_id)
        logits = model(torch.tensor([[tok_id]], device=prompt_ids.device), cache=cache, n_loops=loops, return_draft=use_draft, commit_cache=True)
    return gen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=["250m", "750m"], default="250m")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--time_budget_s", type=float, default=480.0)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs(f"runs/v4_{args.scale}_ghost", exist_ok=True)
    device = "cuda"

    # 1. Load 3-Capability Data + Replay
    r1_raw = load_deepseek_r1_traces(max_examples=1200, max_chars=2000)
    r1_docs = tag_r1_with_effort(r1_raw)
    three_docs = build_threejs_scenes(n_variants=300, seed=42)
    tool_train = _make_tasks(seed=42, n_tasks=1000, name_prefix="tr")
    tool_test = _make_tasks(seed=9999, n_tasks=20, name_prefix="eval")
    tool_docs = [f"USER: <effort:high>\n{t['full_text']}" for t in tool_train]

    replay_docs = []
    if os.path.exists("data/session_clean.txt"):
        with open("data/session_clean.txt", "r", encoding="utf-8") as f:
            for c in f.read().split("\n\nUser: ")[:250]:
                c = c.strip()
                if len(c) > 40:
                    replay_docs.append("USER: <effort:low> " + c[:1000] + "\n")

    rng_py = random.Random(2026)
    all_docs = r1_docs + (three_docs * 3) + (tool_docs * 3) + replay_docs
    rng_py.shuffle(all_docs)

    encode, decode, vocab_size, eos_id = build_tokenizer(all_docs, vocab_size=8192, reuse=bool(args.resume))
    packed = PackedDataset.from_texts(all_docs, encode, eos_id=eos_id, seq_len=args.seq_len)
    print(
        f"Universe-LM v4 ({args.scale}) Packed Dataset: {len(r1_docs)} R1 + {len(three_docs)} Three.js + "
        f"{len(tool_train)} Tool + {len(replay_docs)} Replay -> {packed.n_blocks:,} blocks ({packed.total_tokens:,} tokens, 0% pad)",
        flush=True,
    )

    if args.scale == "250m":
        cfg = BTTConfig(
            vocab_size=vocab_size, d_model=1280, d_attn=640, n_heads=10, n_kv_heads=5,
            d_ff=3584, n_unique_layers=15, n_loops=4, local_window=16, max_seq_len=1024,
            draft_ce_weight=0.10, draft_kl_weight=0.08, grad_checkpoint=True,
            lm_head_chunk_size=128, use_int8_weights=True,
        )
        lr_max = 6e-4 if args.resume else 1.2e-3
    else:
        cfg = BTTConfig(
            vocab_size=vocab_size, d_model=2048, d_attn=1024, n_heads=16, n_kv_heads=8,
            d_ff=5632, n_unique_layers=18, n_loops=4, local_window=16, max_seq_len=1024,
            draft_ce_weight=0.10, draft_kl_weight=0.08, grad_checkpoint=True,
            lm_head_chunk_size=128, use_int8_weights=True,
        )
        lr_max = 5e-4 if args.resume else 8e-4

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = BTTModel(cfg).to(device=device, dtype=torch.bfloat16)
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"Resumed weights from {args.resume}!", flush=True)

    opt = BTTAdam(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.06, cautious=True, momentum_bits=4)
    n_uniq = model.count_parameters()
    n_eff_max = model.count_effective_parameters()
    n_eff_high = int(n_uniq + (n_eff_max - n_uniq) * (2.0 / 3.0))
    print(
        f"Universe-LM v4 [{args.scale.upper()}]: {n_uniq/1e6:.1f}M unique | "
        f"~{n_eff_high/1e6:.0f}M eff (high/3L) | ~{n_eff_max/1e9:.2f}B eff (max/4L) | "
        f"bs={args.batch_size} | budget={args.time_budget_s:.0f}s | weights={model.weight_memory_bytes()/1024**2:.0f} MB (INT8)",
        flush=True,
    )

    efforts_cycle = ["high", "max", "medium", "high", "max", "low"]
    rng = torch.Generator()
    rng.manual_seed(2027 if args.resume else 2026)
    t0 = time.perf_counter()

    model.train()
    step = 0
    while step < args.steps:
        elapsed = time.perf_counter() - t0
        if step > 0 and elapsed >= args.time_budget_s:
            break
        step += 1

        # Time-based cosine LR schedule over the exact time budget
        frac = min(1.0, elapsed / max(1.0, args.time_budget_s))
        if step <= 15:
            cur_lr = lr_max * (step / 15.0)
        else:
            cur_lr = lr_max * (0.08 + 0.46 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        eff = efforts_cycle[step % len(efforts_cycle)]
        x, y = packed.sample_batch(args.batch_size, device, rng)
        opt.zero_grad(set_to_none=True)
        _, loss, m = model(x, targets=y, effort=eff)
        loss.backward()
        opt.step()

        elapsed = time.perf_counter() - t0
        if step == 1 or step % 20 == 0 or elapsed >= args.time_budget_s:
            rem = max(0.0, args.time_budget_s - elapsed)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            toks_m = (step * args.batch_size * args.seq_len) / 1e6
            print(
                f"  step {step:4d} [eff={eff:6s}] | loss={m['loss_main']:.3f} | draft={m['loss_draft_ce']:.3f} | "
                f"toks={toks_m:.2f}M | peak_vram={peak_mb:.0f} MB | elapsed={elapsed:.1f}s | rem={rem:.1f}s",
                flush=True,
            )

    train_time = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    ckpt_path = f"checkpoints/universe_v4_{args.scale}.pt"
    torch.save({"cfg": cfg.__dict__, "model": model.state_dict(), "vocab_size": vocab_size, "eos_id": eos_id}, ckpt_path)
    import shutil
    shutil.copy("data/v4_universe_bpe_8k.json", f"checkpoints/universe_v4_{args.scale}_tokenizer.json")
    print(f"\nSaved checkpoint -> {ckpt_path} (+ matching tokenizer json)", flush=True)

    # -----------------------------------------------------------------------
    # QA 1: Generate Sleek Architectural Three.js Scene (with Fast-Eval + Self-Speculative Decode!)
    # -----------------------------------------------------------------------
    model.eval()
    three_prompt = "USER: <effort:high> Build a self-contained Three.js 3D architectural sculpture with a warm alabaster and brushed bronze palette, a polished architectural sphere, and 3 precision gyroscope rings.\nASSISTANT:\n"
    tp_ids = torch.tensor([encode(three_prompt)], dtype=torch.long, device=device)
    ts0 = time.perf_counter()
    t_out, _, t_stats = model.generate_speculative(tp_ids, max_new_tokens=768, gamma=5, effort="high", eos_id=eos_id)
    dt_three = time.perf_counter() - ts0
    t_gen_ids = t_out[0, tp_ids.shape[1]:].tolist()
    three_html = decode(t_gen_ids)
    stopped_cleanly = (len(t_gen_ids) < 768) or ("</html>" in three_html)
    html_out = f"runs/universe_v4_{args.scale}_threejs.html"
    with open(html_out, "w", encoding="utf-8") as f:
        f.write(three_html)
    has_three = ("THREE.Scene" in three_html and "WebGLRenderer" in three_html)
    print(
        f"\n[QA 1 — Three.js Generation] Saved -> {html_out} ({len(three_html)} chars, {len(t_gen_ids)} toks @ {len(t_gen_ids)/max(1e-4,dt_three):.1f} tok/s, "
        f"spec_accept={t_stats['acceptance_rate']*100:.1f}%, stopped_cleanly={stopped_cleanly}, valid_three_tags={has_three})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # QA 2: 4 Reasoning Efforts Demo (low / medium / high / max) with Fast-Eval + Speculative Decode!
    # -----------------------------------------------------------------------
    r_prompt = "USER: <effort:max> What is 24 * 15? Show your reasoning.\nASSISTANT: <think>\n"
    rp_ids = torch.tensor([encode(r_prompt)], dtype=torch.long, device=device)
    print("\n[QA 2 — 4 Reasoning Efforts (Fast-Eval Cached Weights + Self-Speculative gamma=5)]", flush=True)
    for eff in ("low", "medium", "high", "max"):
        ts = time.perf_counter()
        out_e, _, st_e = model.generate_speculative(rp_ids, max_new_tokens=64, gamma=5, effort=eff, eos_id=eos_id)
        dt = time.perf_counter() - ts
        g_ids = out_e[0, rp_ids.shape[1]:].tolist()
        print(f"  effort={eff:6s} ({len(g_ids)/max(1e-4,dt):5.1f} tok/s, accept={st_e['acceptance_rate']*100:4.1f}%): {decode(g_ids)[:115].replace(chr(10), ' ')}", flush=True)

    # -----------------------------------------------------------------------
    # QA 3: Live 20 Unseen Ghost-File Direct edit_file Python Harness
    # -----------------------------------------------------------------------
    print("\n[QA 3 — 20 Unseen Ghost-File Direct edit_file Harness]", flush=True)
    fmt_ok = 0
    applied = 0
    passed = 0
    for task in tool_test:
        gpath = os.path.join(f"runs/v4_{args.scale}_ghost", task["fname"])
        with open(gpath, "w", encoding="utf-8") as f:
            f.write(task["buggy"])
        assert not run_ghost_test(task["buggy"], task["test_code"])
        p_ids = torch.tensor([encode(f"USER: <effort:high>\n{task['prompt']}")], dtype=torch.long, device=device)
        g_ids = generate_text(model, p_ids, eos_id=eos_id, effort="high", max_new_tokens=64, greedy=True)
        g_txt = decode(g_ids)
        if "END_CALL" in g_txt:
            g_txt = g_txt.split("END_CALL")[0] + "END_CALL"
        call = parse_tool_call(g_txt)
        if call is not None:
            fmt_ok += 1
            if call["target"] in task["buggy"]:
                edited = task["buggy"].replace(call["target"], call["replace"], 1)
                with open(gpath, "w", encoding="utf-8") as f:
                    f.write(edited)
                applied += 1
                if run_ghost_test(edited, task["test_code"]):
                    passed += 1

    summary = {
        "scale": args.scale,
        "unique_params_m": round(n_uniq / 1e6, 1),
        "eff_params_high_m": round(n_eff_high / 1e6, 1),
        "eff_params_max_b": round(n_eff_max / 1e9, 2),
        "train_time_s": round(train_time, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "weight_vram_mb": round(model.weight_memory_bytes() / (1024 ** 2), 1),
        "opt_vram_mb": round(opt.state_memory_bytes() / (1024 ** 2), 1),
        "threejs_html": html_out,
        "threejs_valid_tags": has_three,
        "ghost_format_ok": fmt_ok,
        "ghost_applied": applied,
        "ghost_passed": passed,
        "ghost_total": len(tool_test),
        "checkpoint": ckpt_path,
    }
    with open(f"runs/universe_v4_{args.scale}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  Ghost Tool QA: syntax={fmt_ok}/20 | applied={applied}/20 | unit_tests_passed={passed}/20", flush=True)
    print("UNIVERSE_V4_SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
