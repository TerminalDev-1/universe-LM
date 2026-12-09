# Copyright (c) 2026 Talmeez Ahmad
"""
Universe-LM v5 (U-Attention + Native Adaptive Looping) Head-to-Head Benchmark on gpupc:
Part A — TinyShakespeare Byte-Level (400 steps, bs=8, seq_len=512):
  1. Stock Transformer + Stock AdamW (baseline)
  2. Universe-LM v4 (2xAttn + T/2 pair-blending + separate draft adapter) + BTT-Adam v2 (INT4 m)
  3. Universe-LM v5 (U-Attention full T x T latent KV + Native Adaptive Looping) + BTT-Adam v2 (INT4 m)

Part B — Long-Context Exact Recall Test (seq_len=1024, needle planted >900 tokens earlier):
  Head-to-head Universe-LM v4 (T/2 pair-blending) vs Universe-LM v5 (Full T x T U-Attention)
  to prove whether keeping full T x T resolution beats T/2 compression on exact long-range memory!

Reports BOTH Unique & Effective Parameters on every single arm.
"""

import json
import math
import os
import time
import urllib.request
import torch
import torch.nn.functional as F

from btt.model import BTTConfig, BTTModel
from btt.attention import UniverseV5Config, UniverseV5Model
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
    total_loops = 0.0
    is_looped = isinstance(model, (BTTModel, UniverseV5Model))
    is_v5 = isinstance(model, UniverseV5Model)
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
        if is_looped:
            total_draft += m["loss_draft_ce"]
        if is_v5:
            total_loops += m["mean_loops"]
    model.train()
    vl = total_loss / eval_batches
    res = {"val_loss": vl, "val_ppl": math.exp(min(20.0, vl))}
    if is_looped:
        res["val_draft_loss"] = total_draft / eval_batches
    if is_v5:
        res["val_mean_loops"] = total_loops / eval_batches
    return res


def run_lm_arm(name, kind, train_data, val_data, vocab_size, steps=400, batch_size=8, seq_len=512, lr=6e-4):
    device = "cuda"
    print(f"\n{'='*72}\nRUNNING: {name}\n{'='*72}", flush=True)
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
    elif kind == "v4":
        cfg = BTTConfig(
            vocab_size=vocab_size, d_model=384, d_attn=192, n_heads=6, n_kv_heads=3,
            d_ff=1152, n_unique_layers=6, n_loops=3, local_window=16, max_seq_len=2048,
            draft_ce_weight=0.10, draft_kl_weight=0.08, grad_checkpoint=True,
            lm_head_chunk_size=128, use_int8_weights=False,
        )
        model = BTTModel(cfg).to(device=device, dtype=torch.bfloat16)
        opt = BTTAdam(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, cautious=True, momentum_bits=4)
        n_uniq = model.count_parameters()
        n_eff = model.count_effective_parameters()
        use_autocast = False
    elif kind == "v5":
        cfg = UniverseV5Config(
            vocab_size=vocab_size, d_model=384, n_heads=6, d_nope=48, d_rope=16, d_v=64,
            d_latent=64, d_ff=1088, n_unique_layers=6, n_loops=3, max_seq_len=2048,
            target_loops=2.0, halt_loss_weight=0.02, final_loop_anchor=0.85,
            grad_checkpoint=True, lm_head_chunk_size=128, use_int8_weights=False,
        )
        model = UniverseV5Model(cfg).to(device=device, dtype=torch.bfloat16)
        opt = BTTAdam(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, cautious=True, momentum_bits=4)
        n_uniq = model.count_parameters()
        n_eff = model.count_effective_parameters()
        use_autocast = False
    else:
        raise ValueError(kind)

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
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 100 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            eta = (elapsed / step) * (steps - step)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            extra = f" | mean_loops={m['mean_loops']:.2f}" if kind == "v5" else ""
            print(f"  step {step:3d}/{steps} | loss={m['loss_main']:.3f}{extra} | peak_vram={peak_mb:.0f} MB | elapsed={elapsed:.1f}s | eta={eta:.1f}s", flush=True)

    train_time = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    weight_mb = (
        model.weight_memory_bytes()
        if isinstance(model, (BTTModel, UniverseV5Model))
        else sum(p.numel() * p.element_size() for p in model.parameters())
    ) / (1024 ** 2)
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
    std_tps = None
    spec_tps = None
    adapt_tps = None
    accept_pct = None
    adapt_avg_loops = None
    adapt_hist = None

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
        if isinstance(model, UniverseV5Model):
            # Standard full-depth decode
            _ = model.generate_standard(p128, 16)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            _ = model.generate_standard(p128, 128)
            torch.cuda.synchronize()
            std_tps = 128.0 / (time.perf_counter() - ts)

            # Adaptive early-exit decode
            _ = model.generate_adaptive(p128, 16, halt_threshold=0.5)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            _, _, astats = model.generate_adaptive(p128, 128, halt_threshold=0.5)
            torch.cuda.synchronize()
            adapt_tps = 128.0 / (time.perf_counter() - ts)
            adapt_avg_loops = round(astats["avg_loops"], 2)
            adapt_hist = astats["loop_hist"]

            # Zero-head native self-speculative decode
            _ = model.generate_speculative(p128, 16, gamma=5)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            _, _, sstats = model.generate_speculative(p128, 128, gamma=5)
            torch.cuda.synchronize()
            spec_tps = 128.0 / (time.perf_counter() - ts)
            accept_pct = round(sstats["acceptance_rate"] * 100.0, 1)
        elif isinstance(model, BTTModel):
            _ = model.generate_standard(p128, 16)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            _ = model.generate_standard(p128, 128)
            torch.cuda.synchronize()
            std_tps = 128.0 / (time.perf_counter() - ts)

            _ = model.generate_speculative(p128, 16, gamma=5)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            _, _, sstats = model.generate_speculative(p128, 128, gamma=5)
            torch.cuda.synchronize()
            spec_tps = 128.0 / (time.perf_counter() - ts)
            accept_pct = round(sstats["acceptance_rate"] * 100.0, 1)
        else:
            _ = model.generate(p128, 16)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            _ = model.generate(p128, 128)
            torch.cuda.synchronize()
            std_tps = 128.0 / (time.perf_counter() - ts)

    res = {
        "name": name,
        "unique_params_m": round(n_uniq / 1e6, 2),
        "effective_params_m": round(n_eff / 1e6, 2),
        "val_loss": round(vm["val_loss"], 4),
        "val_ppl": round(vm["val_ppl"], 2),
        "train_time_s": round(train_time, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "weight_mb": round(weight_mb, 1),
        "opt_mb": round(opt_mb, 1),
        "weight_plus_opt_mb": round(weight_mb + opt_mb, 1),
        "kv_cache_1024_kb": round(kv_kb, 1),
        "std_tps": round(std_tps, 1) if std_tps else None,
        "spec_tps": round(spec_tps, 1) if spec_tps else None,
        "accept_pct": accept_pct,
        "adapt_tps": round(adapt_tps, 1) if adapt_tps else None,
        "adapt_avg_loops": adapt_avg_loops,
        "adapt_hist": adapt_hist,
    }
    print(f"RESULT: {json.dumps(res)}", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return res


def make_needle_batch(batch_size: int, seq_len: int, vocab_size: int, device: str, rng: torch.Generator):
    """
    Long-context exact associative-recall needle test at seq_len=1024:
    - Filler tokens in [4, vocab_size)
    - Special marker token 1 = KEY_START, 2 = VAL_START, 3 = QUERY
    - Plants 4 distinct (2-token key -> 2-token value) pairs in positions [16..160]
      (well over 850 tokens before the query, completely outside v4's W=16 window!)
    - At the very end of the 1024-token sequence, emits [QUERY, key_0, key_1] and
      asks the model to predict [val_0, val_1] verbatim!
    """
    x = torch.randint(4, vocab_size, (batch_size, seq_len), generator=rng)
    y = torch.full((batch_size, seq_len), -100, dtype=torch.long)

    for b in range(batch_size):
        # Plant 4 distinct keys + values early in the sequence (both even and odd offsets!)
        pairs = []
        base_pos = int(torch.randint(10, 40, (1,), generator=rng).item())
        for p_idx in range(4):
            pos = base_pos + p_idx * 25 + (p_idx % 2)  # mix even & odd alignments
            k0 = int(torch.randint(4, 64, (1,), generator=rng).item())
            k1 = int(torch.randint(4, 64, (1,), generator=rng).item())
            v0 = int(torch.randint(64, vocab_size, (1,), generator=rng).item())
            v1 = int(torch.randint(64, vocab_size, (1,), generator=rng).item())
            x[b, pos:pos + 6] = torch.tensor([1, k0, k1, 2, v0, v1])
            pairs.append((k0, k1, v0, v1))

        # Pick one of the 4 pairs to query at the very end (>850 tokens later!)
        chosen = int(torch.randint(0, 4, (1,), generator=rng).item())
        k0, k1, v0, v1 = pairs[chosen]
        q_pos = seq_len - 5
        x[b, q_pos:q_pos + 5] = torch.tensor([3, k0, k1, v0, v1])
        # Predict v0 from [3, k0, k1] and v1 from [3, k0, k1, v0]
        y[b, q_pos + 2] = v0
        y[b, q_pos + 3] = v1

    return x.to(device), y.to(device)


def run_long_context_recall(kind: str, steps: int = 250, batch_size: int = 8, seq_len: int = 1024, lr: float = 1e-3):
    device = "cuda"
    vocab_size = 128
    print(f"\n{'='*72}\nLONG-CONTEXT T=1024 EXACT RECALL: {kind.upper()}\n{'='*72}", flush=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.cuda.empty_cache()

    if kind == "v4":
        cfg = BTTConfig(
            vocab_size=vocab_size, d_model=192, d_attn=96, n_heads=4, n_kv_heads=2,
            d_ff=384, n_unique_layers=4, n_loops=2, local_window=16, max_seq_len=1024,
            grad_checkpoint=True, lm_head_chunk_size=128,
        )
        model = BTTModel(cfg).to(device=device, dtype=torch.bfloat16)
    else:
        cfg = UniverseV5Config(
            vocab_size=vocab_size, d_model=192, n_heads=4, d_nope=32, d_rope=16, d_v=48,
            d_latent=32, d_ff=384, n_unique_layers=4, n_loops=2, max_seq_len=1024,
            target_loops=1.6, halt_loss_weight=0.01, grad_checkpoint=True, lm_head_chunk_size=128,
        )
        model = UniverseV5Model(cfg).to(device=device, dtype=torch.bfloat16)

    n_uniq = model.count_parameters()
    n_eff = model.count_effective_parameters()
    print(f"Params: {n_uniq/1e6:.2f}M unique / {n_eff/1e6:.2f}M effective", flush=True)
    opt = BTTAdam(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, cautious=True, momentum_bits=4)

    train_rng = torch.Generator()
    train_rng.manual_seed(2026)

    model.train()
    for step in range(1, steps + 1):
        x, y = make_needle_batch(batch_size, seq_len, vocab_size, device, train_rng)
        opt.zero_grad(set_to_none=True)
        _, loss, m = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 50 == 0 or step == steps:
            print(f"  step {step:3d}/{steps} | needle_loss={m['loss_main']:.3f}", flush=True)

    # Evaluate exact needle retrieval accuracy on 200 unseen sequences
    model.eval()
    eval_rng = torch.Generator()
    eval_rng.manual_seed(9999)
    correct_tok = 0
    total_tok = 0
    exact_both = 0
    total_seq = 0
    with torch.no_grad():
        for _ in range(25):
            x, y = make_needle_batch(8, seq_len, vocab_size, device, eval_rng)
            logits = model(x)  # (B, T, V)
            preds = logits.argmax(dim=-1)
            q_pos = seq_len - 5
            p0 = preds[:, q_pos + 2] == y[:, q_pos + 2]
            p1 = preds[:, q_pos + 3] == y[:, q_pos + 3]
            correct_tok += int(p0.sum().item() + p1.sum().item())
            total_tok += 16
            exact_both += int((p0 & p1).sum().item())
            total_seq += 8

    res = {
        "kind": kind,
        "unique_params_m": round(n_uniq / 1e6, 2),
        "effective_params_m": round(n_eff / 1e6, 2),
        "token_recall_pct": round(100.0 * correct_tok / total_tok, 1),
        "exact_pair_recall_pct": round(100.0 * exact_both / total_seq, 1),
    }
    print(f"RECALL RESULT: {json.dumps(res)}", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return res


def main():
    import sys
    train_data, val_data, vocab_size = load_tinyshakespeare()
    if "--only-v5" in sys.argv:
        steps = 400
        if "--steps" in sys.argv:
            steps = int(sys.argv[sys.argv.index("--steps") + 1])
        run_lm_arm(f"3. Universe-LM v5 (Latent Attention Full TxT + Adaptive Loop, {steps} steps) + BTT-Adam v2 INT4", "v5", train_data, val_data, vocab_size, steps=steps)
        return
    lm_results = [
        run_lm_arm("1. Stock Transformer (6L) + Stock AdamW", "stock", train_data, val_data, vocab_size),
        run_lm_arm("2. Universe-LM v4 (T/2 Pair-Blend) + BTT-Adam v2 INT4", "v4", train_data, val_data, vocab_size),
        run_lm_arm("3. Universe-LM v5 (U-Attention Full TxT + Adaptive Loop) + BTT-Adam v2 INT4", "v5", train_data, val_data, vocab_size),
    ]

    recall_results = [
        run_long_context_recall("v4"),
        run_long_context_recall("v5"),
    ]

    os.makedirs("runs", exist_ok=True)
    out = {"lm_benchmark": lm_results, "long_context_recall_1024": recall_results}
    with open("runs/benchmark_v5_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved runs/benchmark_v5_results.json")


if __name__ == "__main__":
    main()
