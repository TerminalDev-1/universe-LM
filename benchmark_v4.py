# Copyright (c) 2026 Talmeez Ahmad
"""
Universe-LM v4 Head-to-Head Benchmark on gpupc (RTX 4060 Ti 8 GB):
  1. Stock Transformer + Stock AdamW (baseline)
  2. Universe-LM v4 (Option B 2-Chunk KV + Chunked Loss + BF16) + BTT-Adam v2 (INT4 m)
  3. Universe-LM v4 (Option B 2-Chunk KV + Chunked Loss + GPU-Resident INT8 Weights) + BTT-Adam v2 (INT4 m)
Reports BOTH Unique & Effective Parameters, Val Loss/PPL, Peak Train VRAM, Weight+Opt VRAM,
KV Cache (T=1024), and Self-Speculative Decode tok/s + Acceptance!
"""

import json
import math
import os
import time
import urllib.request
import torch

from btt.model import BTTConfig, BTTModel
from btt.baseline import StockConfig, StockTransformer
from btt.optim import BTTAdam


def load_tinyshakespeare():
    os.makedirs("data", exist_ok=True)
    txt_path = "data/tinyshakespeare.txt"
    if not os.path.exists(txt_path):
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, txt_path)
    with open(txt_path, "r", encoding="utf-8") as f:
        raw = f.read().encode("utf-8")
    ids = torch.tensor(list(raw), dtype=torch.long)
    split = int(0.9 * len(ids))
    return ids[:split], ids[split:], 256


@torch.no_grad()
def evaluate(model, val_data, batch_size, seq_len, device, use_autocast=False):
    model.eval()
    total_loss = 0.0
    total_draft = 0.0
    is_btt = isinstance(model, BTTModel)
    eval_batches = 20
    for i in range(eval_batches):
        start = (i * batch_size * seq_len) % (len(val_data) - batch_size * (seq_len + 1))
        xs = [val_data[start + b * seq_len:start + (b + 1) * seq_len] for b in range(batch_size)]
        ys = [val_data[start + b * seq_len + 1:start + (b + 1) * seq_len + 1] for b in range(batch_size)]
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
            _, _, m = model(x, targets=y)
        total_loss += m["loss_main"]
        if is_btt:
            total_draft += m["loss_draft_ce"]
    model.train()
    vl = total_loss / eval_batches
    res = {"val_loss": vl, "val_ppl": math.exp(min(20.0, vl))}
    if is_btt:
        res["val_draft_loss"] = total_draft / eval_batches
    return res


def run_arm(name, kind, train_data, val_data, vocab_size, steps=400, batch_size=8, seq_len=512, lr=6e-4):
    device = "cuda"
    print(f"\n{'='*70}\nRUNNING: {name}\n{'='*70}", flush=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    if kind == "stock":
        cfg = StockConfig(vocab_size=vocab_size, d_model=384, n_heads=6, n_kv_heads=3, d_ff=1024, n_layers=6, max_seq_len=2048)
        model = StockTransformer(cfg).to(device=device, dtype=torch.float32)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
        n_uniq = model.count_parameters()
        n_eff = n_uniq
        use_autocast = True
    else:
        use_i8 = (kind == "v4_int8")
        cfg = BTTConfig(
            vocab_size=vocab_size, d_model=384, d_attn=192, n_heads=6, n_kv_heads=3,
            d_ff=1152, n_unique_layers=6, n_loops=3, local_window=16, max_seq_len=2048,
            draft_ce_weight=0.10, draft_kl_weight=0.08, grad_checkpoint=True,
            lm_head_chunk_size=128, use_int8_weights=use_i8,
        )
        model = BTTModel(cfg).to(device=device, dtype=torch.bfloat16)
        opt = BTTAdam(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, cautious=True, momentum_bits=4)
        n_uniq = model.count_parameters()
        n_eff = model.count_effective_parameters()
        use_autocast = False

    print(f"Params: {n_uniq/1e6:.2f}M unique / {n_eff/1e6:.2f}M effective", flush=True)
    rng = torch.Generator()
    rng.manual_seed(1337)
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        if step <= 40:
            cur_lr = lr * (step / 40.0)
        else:
            prog = (step - 40) / max(1, steps - 40)
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, len(train_data) - seq_len - 1, (batch_size,), generator=rng)
        x = torch.stack([train_data[i:i + seq_len] for i in idx]).to(device, non_blocking=True)
        y = torch.stack([train_data[i + 1:i + 1 + seq_len] for i in idx]).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
            _, loss, m = model(x, targets=y)
        loss.backward()
        if kind != "v4_int8":
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 100 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            eta = (elapsed / step) * (steps - step)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            print(f"  step {step:3d}/{steps} | loss={m['loss_main']:.3f} | peak_vram={peak_mb:.0f} MB | elapsed={elapsed:.1f}s | eta={eta:.1f}s", flush=True)

    train_time = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    weight_mb = (model.weight_memory_bytes() if isinstance(model, BTTModel) else sum(p.numel() * p.element_size() for p in model.parameters())) / (1024 ** 2)
    if isinstance(opt, BTTAdam):
        opt_mb = opt.state_memory_bytes() / (1024 ** 2)
    else:
        opt_mb = sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if isinstance(v, torch.Tensor)) / (1024 ** 2)

    vm = evaluate(model, val_data, batch_size, seq_len, device, use_autocast=use_autocast)

    # Measure KV cache at T=1024 + decode speed
    model.eval()
    p1024 = val_data[:1024].unsqueeze(0).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
        c1024 = model.create_cache()
        _ = model(p1024, cache=c1024)
    kv_kb = c1024.memory_bytes() / 1024.0
    del c1024

    p128 = val_data[:128].unsqueeze(0).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
        if isinstance(model, BTTModel):
            _ = model.generate_speculative(p128, 16, gamma=5)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            _, _, stats = model.generate_speculative(p128, 128, gamma=5)
            torch.cuda.synchronize()
            spec_tps = 128.0 / (time.perf_counter() - ts)
            accept_pct = round(stats["acceptance_rate"] * 100.0, 1)
        else:
            _ = model.generate(p128, 16)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            _ = model.generate(p128, 128)
            torch.cuda.synchronize()
            spec_tps = 128.0 / (time.perf_counter() - ts)
            accept_pct = None

    res = {
        "name": name,
        "unique_params_m": round(n_uniq / 1e6, 2),
        "effective_params_m": round(n_eff / 1e6, 2),
        "val_loss": round(vm["val_loss"], 4),
        "val_ppl": round(vm["val_ppl"], 2),
        "peak_train_vram_mb": round(peak_mb, 1),
        "weight_vram_mb": round(weight_mb, 1),
        "opt_state_vram_mb": round(opt_mb, 1),
        "kv_cache_kb_at_1024": round(kv_kb, 1),
        "decode_tok_s": round(spec_tps, 1),
        "spec_acceptance_pct": accept_pct,
        "train_time_s": round(train_time, 1),
    }
    print("RESULT:", json.dumps(res), flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return res


def main():
    os.makedirs("runs", exist_ok=True)
    tr, va, vs = load_tinyshakespeare()
    results = [
        run_arm("1. Stock Transformer + Stock AdamW", "stock", tr, va, vs, steps=400),
        run_arm("2. Universe-LM v4 (BF16, 2-Chunk KV) + BTT-Adam v2 (INT4 m)", "v4_bf16", tr, va, vs, steps=400),
        run_arm("3. Universe-LM v4 (INT8 Weights, 2-Chunk KV) + BTT-Adam v2 (INT4 m)", "v4_int8", tr, va, vs, steps=400, lr=8e-4),
    ]
    with open("runs/benchmark_v4_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nFINAL V4 SUMMARY:")
    for r in results:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
