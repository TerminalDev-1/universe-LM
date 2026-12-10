# Copyright (c) 2026 Talmeez Ahmad
"""
Head-to-Head 3D Generation Benchmark on 1x RTX 4060 Ti (8 GB VRAM):
  1. Universe-LM-v5-1B (1.05B unique / 315.4M active / 3.13B-4.17B effective, INT8/BF16, Adaptive Looping)
  2. Qwen/Qwen3-1.7B (1.7B dense BF16, non-thinking direct HTML mode)
  3. Qwen/Qwen3-4B (4.0B dense 4-bit NF4, non-thinking direct HTML mode)

Exact same 2 prompts:
  - Task A: Interactive 3D Voxel Forest Island (Three.js)
  - Task B: Interactive WebGL GLSL Raymarched Black Hole (gravitational lensing + accretion disk)
"""

import gc
import json
import os
import re
import time
import torch

os.makedirs("demos", exist_ok=True)
os.makedirs("runs", exist_ok=True)

TASKS = [
    (
        "voxel_forest",
        "Build a self-contained interactive Three.js 3D voxel forest island with pine trees, a river, drifting clouds, and crisp daylight lighting.",
    ),
    (
        "webgl_blackhole",
        "Build a self-contained interactive WebGL GLSL raymarched black hole with gravitational lensing, an Einstein photon ring, a swirling accretion disk with warm golden-amber accretion, and mouse drag orbit.",
    ),
]


def extract_html(text: str) -> str:
    # Strip markdown code fences if a model wrapped its HTML in ```html ... ```
    m = re.search(r"```(?:html)?\s*(<!DOCTYPE html>.*?</html>)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(<!DOCTYPE html>.*?</html>)", text, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    m3 = re.search(r"(<html.*?</html>)", text, flags=re.DOTALL | re.IGNORECASE)
    if m3:
        return m3.group(1).strip()
    return text.strip()


def run_universe_v5():
    from tokenizers import Tokenizer
    from btt.attention import UniverseV5Config, UniverseV5Model

    print("\n=== BENCHMARKING Universe-LM-v5-1B ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    ckpt = torch.load("checkpoints/universe_v5_1b_moe.pt", map_location="cpu", weights_only=True)
    cfg = UniverseV5Config(**ckpt["cfg"])
    model = UniverseV5Model(cfg).to("cuda", dtype=torch.bfloat16).eval()
    model.load_state_dict(ckpt["model"])
    model.enable_eval_weight_cache(True)
    tok = Tokenizer.from_file("checkpoints/universe_v5_1b_moe_tokenizer.json")
    eos = ckpt["eos_id"]

    results = {}
    for key, prompt_txt in TASKS:
        prompt = f"USER: <effort:high> {prompt_txt}\nASSISTANT:\n"
        ids = tok.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out, _, st = model.generate_adaptive(x, max_new_tokens=2000, halt_threshold=0.55, eos_id=eos)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen_ids = out[0, len(ids):].tolist()
        if eos in gen_ids:
            gen_ids = gen_ids[:gen_ids.index(eos)]
        raw = tok.decode(gen_ids)
        html = extract_html(raw)
        out_path = f"demos/bench_universe_v5_{key}.html"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html)
        tps = len(gen_ids) / max(1e-6, dt)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        results[key] = {
            "path": out_path,
            "tokens": len(gen_ids),
            "chars": len(html),
            "closed_html": "</html>" in html.lower(),
            "time_s": round(dt, 2),
            "tps": round(tps, 1),
            "avg_loops": round(st["avg_loops"], 2),
            "peak_vram_mb": round(peak_mb, 1),
        }
        print(f"  [Universe-LM-v5-1B] {key}: {results[key]}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model": "Universe-LM-v5-1B",
        "params": "1.05B unique / 315.4M active / 3.13B eff (3L) / 4.17B eff (4L)",
        "tasks": results,
    }


def run_qwen(repo_id: str, short_name: str, load_4bit: bool):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"\n=== BENCHMARKING {repo_id} (4bit={load_4bit}) ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
    kwargs = {"local_files_only": True, "device_map": "cuda"}
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(repo_id, **kwargs).eval()

    results = {}
    for key, prompt_txt in TASKS:
        messages = [
            {
                "role": "system",
                "content": "You are an expert WebGL and Three.js graphics engineer. Output ONLY a complete, runnable, self-contained HTML file starting with <!DOCTYPE html> and ending with </html>. No explanations.",
            },
            {"role": "user", "content": prompt_txt},
        ]
        try:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        in_len = inputs["input_ids"].shape[1]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=2000,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen_ids = out[0, in_len:].tolist()
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
        html = extract_html(raw)
        out_path = f"demos/bench_{short_name}_{key}.html"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html)
        tps = len(gen_ids) / max(1e-6, dt)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        results[key] = {
            "path": out_path,
            "tokens": len(gen_ids),
            "chars": len(html),
            "closed_html": "</html>" in html.lower(),
            "time_s": round(dt, 2),
            "tps": round(tps, 1),
            "peak_vram_mb": round(peak_mb, 1),
        }
        print(f"  [{short_name}] {key}: {results[key]}", flush=True)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model": repo_id,
        "params": "1.7B dense (BF16)" if not load_4bit else "4.0B dense (4-bit NF4)",
        "tasks": results,
    }


def main():
    all_res = [
        run_universe_v5(),
        run_qwen("Qwen/Qwen3-1.7B", "qwen3_1_7b", load_4bit=False),
        run_qwen("Qwen/Qwen3-4B", "qwen3_4b", load_4bit=True),
    ]
    with open("runs/bench_vs_qwen3.json", "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print("\n=== BENCHMARK COMPLETE ===", flush=True)
    print(json.dumps(all_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
