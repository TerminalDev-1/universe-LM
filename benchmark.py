# Copyright (c) 2026 Talmeez Ahmad
"""
3-Way Head-to-Head Benchmark on gpupc (RTX 4060 Ti 8 GB):
  1. Stock Transformer + Stock AdamW (baseline)
  2. BTT v1 (6 unique layers x 3 loops = 18 eff. layers) + Stock AdamW
  3. BTT v1 (6 unique layers x 3 loops = 18 eff. layers) + BTT-Adam (native BF16)

Measures:
  - Validation Loss & Perplexity (real text: WikiText-2 / TinyStories via GPT-2 BPE)
  - Peak Training VRAM (MB) & Optimizer State VRAM (MB)
  - KV-Cache VRAM at T=1024 (KB)
  - Inference tok/s (Stock vs BTT Standard vs BTT Self-Speculative Draft Head + acceptance rate)
"""

import json
import math
import os
import time
import urllib.request
import torch
import torch.nn.functional as F

from btt.model import BTTConfig, BTTModel
from btt.baseline import StockConfig, StockTransformer
from btt.optim import BTTAdam


def load_data(seq_len: int = 512):
    os.makedirs("data", exist_ok=True)
    cache_path = "data/wikitext2_gpt2_tokens.pt"
    if os.path.exists(cache_path):
        d = torch.load(cache_path, weights_only=True)
        return d["train"], d["val"], d["vocab_size"], d["name"]

    # Try HuggingFace datasets (wikitext-2-raw-v1) + GPT-2 tokenizer
    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer
        print("Loading WikiText-2 + GPT-2 tokenizer...", flush=True)
        tok = AutoTokenizer.from_pretrained("gpt2")
        ds = load_dataset("wikitext", "wikitext-2-raw-v1")
        train_text = "\n".join([t for t in ds["train"]["text"] if len(t.strip()) > 0])
        val_text = "\n".join([t for t in ds["validation"]["text"] if len(t.strip()) > 0])
        train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
        val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long)
        vocab_size = tok.vocab_size
        name = "WikiText-2 (GPT-2 BPE)"
        torch.save({"train": train_ids, "val": val_ids, "vocab_size": vocab_size, "name": name}, cache_path)
        return train_ids, val_ids, vocab_size, name
    except Exception as e:
        print(f"HF datasets/tokenizer unavailable ({e}), falling back to TinyShakespeare byte-level...", flush=True)
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        txt_path = "data/tinyshakespeare.txt"
        if not os.path.exists(txt_path):
            urllib.request.urlretrieve(url, txt_path)
        with open(txt_path, "r", encoding="utf-8") as f:
            raw = f.read().encode("utf-8")
        ids = torch.tensor(list(raw), dtype=torch.long)
        split = int(0.9 * len(ids))
        return ids[:split], ids[split:], 256, "TinyShakespeare (Byte-level)"


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: str, rng: torch.Generator):
    max_start = len(data) - seq_len - 1
    idx = torch.randint(0, max_start, (batch_size,), generator=rng)
    x = torch.stack([data[i:i + seq_len] for i in idx]).to(device, non_blocking=True)
    y = torch.stack([data[i + 1:i + 1 + seq_len] for i in idx]).to(device, non_blocking=True)
    return x, y


@torch.no_grad()
def evaluate(model, val_data: torch.Tensor, batch_size: int, seq_len: int, device: str, eval_batches: int = 20, use_bf16_autocast: bool = True):
    model.eval()
    total_loss = 0.0
    total_draft_loss = 0.0
    is_btt = isinstance(model, BTTModel)
    for i in range(eval_batches):
        start = i * batch_size * seq_len
        if start + batch_size * (seq_len + 1) >= len(val_data):
            start = (start) % (len(val_data) - batch_size * (seq_len + 1))
        xs, ys = [], []
        for b in range(batch_size):
            s = start + b * seq_len
            xs.append(val_data[s:s + seq_len])
            ys.append(val_data[s + 1:s + 1 + seq_len])
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_autocast):
            _, _, metrics = model(x, targets=y)
        total_loss += metrics["loss_main"]
        if is_btt:
            total_draft_loss += metrics["loss_draft_ce"]
    model.train()
    val_loss = total_loss / eval_batches
    res = {"val_loss": val_loss, "val_ppl": math.exp(min(20.0, val_loss))}
    if is_btt:
        res["val_draft_loss"] = total_draft_loss / eval_batches
    return res


def optimizer_state_mb(opt) -> float:
    if isinstance(opt, BTTAdam):
        return opt.state_memory_bytes() / (1024 ** 2)
    total = 0
    for st in opt.state.values():
        for v in st.values():
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
    return total / (1024 ** 2)


def benchmark_generation(model, val_data: torch.Tensor, device: str, prompt_len: int = 128, gen_tokens: int = 128):
    model.eval()
    prompt = val_data[:prompt_len].unsqueeze(0).to(device)
    is_btt = isinstance(model, BTTModel)

    # Measure KV cache size at T=1024
    long_prompt = val_data[:1024].unsqueeze(0).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        c1024 = model.create_cache()
        _ = model(long_prompt, cache=c1024)
    kv_kb_1024 = c1024.memory_bytes() / 1024.0
    del c1024
    torch.cuda.empty_cache()

    # Warmup + Standard Decode timing
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if is_btt:
            _ = model.generate_standard(prompt, max_new_tokens=16)
        else:
            _ = model.generate(prompt, max_new_tokens=16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if is_btt:
            out_std, _ = model.generate_standard(prompt, max_new_tokens=gen_tokens)
        else:
            out_std, _ = model.generate(prompt, max_new_tokens=gen_tokens)
        torch.cuda.synchronize()
        dt_std = time.perf_counter() - t0

    res = {
        "kv_cache_kb_at_1024": round(kv_kb_1024, 1),
        "std_decode_tok_s": round(gen_tokens / dt_std, 1),
    }

    if is_btt:
        # Warmup + Self-Speculative Draft-Head Decode timing
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model.generate_speculative(prompt, max_new_tokens=16, gamma=4)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_spec, _, stats = model.generate_speculative(prompt, max_new_tokens=gen_tokens, gamma=4)
            torch.cuda.synchronize()
            dt_spec = time.perf_counter() - t0

        exact_match = torch.equal(out_std, out_spec)
        res["spec_decode_tok_s"] = round(gen_tokens / dt_spec, 1)
        res["spec_speedup_vs_std"] = round((gen_tokens / dt_spec) / (gen_tokens / dt_std), 2)
        res["spec_acceptance_pct"] = round(stats["acceptance_rate"] * 100.0, 1)
        res["spec_exact_match"] = bool(exact_match)

    return res


def run_experiment(
    name: str,
    model_type: str,
    opt_type: str,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    vocab_size: int,
    steps: int = 400,
    batch_size: int = 8,
    seq_len: int = 512,
    lr: float = 6e-4,
    device: str = "cuda",
):
    print(f"\n{'='*70}\nRUNNING: {name}\n{'='*70}", flush=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    if model_type == "stock":
        cfg = StockConfig(
            vocab_size=vocab_size, d_model=384, n_heads=6, n_kv_heads=3,
            d_ff=1024, n_layers=6, max_seq_len=2048,
        )
        model = StockTransformer(cfg)
    else:
        cfg = BTTConfig(
            vocab_size=vocab_size, d_model=384, d_attn=192, n_heads=6, n_kv_heads=3,
            d_ff=1152, n_unique_layers=6, n_loops=3, local_window=16, max_seq_len=2048,
            draft_ce_weight=0.10, draft_kl_weight=0.08, grad_checkpoint=True,
        )
        model = BTTModel(cfg)

    native_bf16 = (opt_type == "btt_adam")
    if native_bf16:
        model = model.to(device=device, dtype=torch.bfloat16)
        opt = BTTAdam(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, cautious=True)
    else:
        model = model.to(device=device, dtype=torch.float32)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)

    n_params = model.count_parameters()
    print(f"Unique params: {n_params/1e6:.2f}M | Native BF16: {native_bf16}", flush=True)

    rng = torch.Generator()
    rng.manual_seed(1337)
    t_start = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        # Cosine LR schedule with 40-step warmup
        if step <= 40:
            cur_lr = lr * (step / 40.0)
        else:
            prog = (step - 40) / max(1, steps - 40)
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x, y = get_batch(train_data, batch_size, seq_len, device, rng)
        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=not native_bf16):
            _, loss, metrics = model(x, targets=y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 50 == 0 or step == steps:
            elapsed = time.perf_counter() - t_start
            eta = (elapsed / step) * (steps - step)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            extra = f" | draft_ce={metrics['loss_draft_ce']:.3f}" if "loss_draft_ce" in metrics else ""
            print(
                f"  step {step:3d}/{steps} | loss_main={metrics['loss_main']:.3f}{extra} | "
                f"peak_vram={peak_mb:.0f} MB | elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                flush=True,
            )

    train_time = time.perf_counter() - t_start
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    opt_mb = optimizer_state_mb(opt)
    weight_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

    val_metrics = evaluate(model, val_data, batch_size=batch_size, seq_len=seq_len, device=device, use_bf16_autocast=not native_bf16)
    gen_metrics = benchmark_generation(model, val_data, device=device, prompt_len=128, gen_tokens=128)

    result = {
        "name": name,
        "unique_params_m": round(n_params / 1e6, 2),
        "effective_layers": 6 if model_type == "stock" else 18,
        "train_time_s": round(train_time, 1),
        "val_loss": round(val_metrics["val_loss"], 4),
        "val_ppl": round(val_metrics["val_ppl"], 2),
        "peak_train_vram_mb": round(peak_vram_mb, 1),
        "weight_vram_mb": round(weight_mb, 1),
        "opt_state_vram_mb": round(opt_mb, 1),
        **gen_metrics,
    }
    if "val_draft_loss" in val_metrics:
        result["val_draft_loss"] = round(val_metrics["val_draft_loss"], 4)

    print(f"RESULT [{name}]: {json.dumps(result)}", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return result


def main():
    os.makedirs("runs", exist_ok=True)
    device = "cuda"
    train_data, val_data, vocab_size, ds_name = load_data(seq_len=512)
    print(f"Dataset: {ds_name} | train={len(train_data):,} tokens | val={len(val_data):,} tokens | vocab={vocab_size}", flush=True)

    results = []
    results.append(run_experiment("1. Stock Transformer + Stock AdamW", "stock", "adamw", train_data, val_data, vocab_size, steps=400))
    results.append(run_experiment("2. BTT v2 (2xAttn 6Lx3) + Stock AdamW", "btt", "adamw", train_data, val_data, vocab_size, steps=400))
    results.append(run_experiment("3. BTT v2 (2xAttn 6Lx3) + BTT-Adam (BF16)", "btt", "btt_adam", train_data, val_data, vocab_size, steps=400))

    out_path = "runs/benchmark_v2_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"dataset": ds_name, "results": results}, f, indent=2)

    print("\n" + "=" * 70)
    print("FINAL 3-WAY BENCHMARK SUMMARY")
    print("=" * 70)
    for r in results:
        print(json.dumps(r))
    print(f"Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
