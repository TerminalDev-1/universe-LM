# Copyright (c) 2026 Talmeez Ahmad
"""
Decode & Bandwidth Benchmark on gpupc (RTX 4060 Ti 8 GB):
Compares Stock Transformer (6L & 18L same-depth) vs BTT v2.1 (Fast-Decode Static KV)
across:
  1. Single-stream B=1 decode tok/s (Standard, Lossless Speculative, Adaptive Early-Exit)
  2. Batched B=16 decode throughput (total tok/s) at T=1024 context (real VRAM bandwidth test!)
"""

import time
import torch
from btt.model import BTTConfig, BTTModel
from btt.baseline import StockConfig, StockTransformer


@torch.no_grad()
def bench_batched_decode(model, B: int, prompt_len: int, gen_tokens: int, is_btt: bool, n_loops: int = 3):
    device = "cuda"
    prompt = torch.randint(0, 256, (B, prompt_len), device=device)
    # Warmup
    c = model.create_cache()
    if is_btt:
        logits = model(prompt, cache=c, n_loops=n_loops, commit_cache=True)
    else:
        logits = model(prompt, cache=c)
    tok = logits[:, -1:, :].argmax(dim=-1)
    for _ in range(4):
        if is_btt:
            logits = model(tok, cache=c, n_loops=n_loops, commit_cache=True)
        else:
            logits = model(tok, cache=c)
        tok = logits[:, -1:, :].argmax(dim=-1)
    del c
    torch.cuda.synchronize()

    # Timed decode
    c = model.create_cache()
    if is_btt:
        logits = model(prompt, cache=c, n_loops=n_loops, commit_cache=True)
    else:
        logits = model(prompt, cache=c)
    tok = logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(gen_tokens):
        if is_btt:
            logits = model(tok, cache=c, n_loops=n_loops, commit_cache=True)
        else:
            logits = model(tok, cache=c)
        tok = logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    kv_mb = c.memory_bytes() / (1024 ** 2)
    return (B * gen_tokens) / dt, kv_mb


def main():
    device = "cuda"
    torch.manual_seed(42)

    # Match our benchmark scale (~9.6-9.8M unique params) + also test 18L same-depth Stock!
    stock_6l = StockTransformer(StockConfig(
        vocab_size=256, d_model=384, n_heads=6, n_kv_heads=3, d_ff=1024, n_layers=6, max_seq_len=2048
    )).to(device=device, dtype=torch.bfloat16).eval()

    stock_18l = StockTransformer(StockConfig(
        vocab_size=256, d_model=384, n_heads=6, n_kv_heads=3, d_ff=1024, n_layers=18, max_seq_len=2048
    )).to(device=device, dtype=torch.bfloat16).eval()

    btt = BTTModel(BTTConfig(
        vocab_size=256, d_model=384, d_attn=192, n_heads=6, n_kv_heads=3, d_ff=1152,
        n_unique_layers=6, n_loops=3, local_window=16, max_seq_len=2048, grad_checkpoint=False
    )).to(device=device, dtype=torch.bfloat16).eval()

    prompt = torch.randint(0, 256, (1, 128), device=device)
    gen_tokens = 128

    print("=== 1. Single-Stream Decode (B=1, prompt=128, gen=128) ===", flush=True)
    with torch.no_grad():
        # Stock 6L
        _ = stock_6l.generate(prompt, 16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = stock_6l.generate(prompt, gen_tokens)
        torch.cuda.synchronize()
        s6_tps = gen_tokens / (time.perf_counter() - t0)

        # Stock 18L (same effective depth!)
        _ = stock_18l.generate(prompt, 16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = stock_18l.generate(prompt, gen_tokens)
        torch.cuda.synchronize()
        s18_tps = gen_tokens / (time.perf_counter() - t0)

        # BTT v2.1 Standard (3 loops)
        _ = btt.generate_standard(prompt, 16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = btt.generate_standard(prompt, gen_tokens)
        torch.cuda.synchronize()
        b_std_tps = gen_tokens / (time.perf_counter() - t0)

        # BTT v2.1 Loop-1 Draft Fast Path (1 loop, same 6L depth as Stock 6L!)
        _ = btt.generate_fast_draft(prompt, 16, conf_thresh=0.0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = btt.generate_fast_draft(prompt, gen_tokens, conf_thresh=0.0)
        torch.cuda.synchronize()
        b_1l_tps = gen_tokens / (time.perf_counter() - t0)

        # BTT v2.1 Self-Speculative (gamma=5, lossless!)
        _ = btt.generate_speculative(prompt, 16, gamma=5)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _, _, stats = btt.generate_speculative(prompt, gen_tokens, gamma=5)
        torch.cuda.synchronize()
        b_spec_tps = gen_tokens / (time.perf_counter() - t0)

    print(f"  Stock 6L  ( 6 eff layers): {s6_tps:6.1f} tok/s")
    print(f"  Stock 18L (18 eff layers): {s18_tps:6.1f} tok/s")
    print(f"  BTT v2.1 Standard (18L)  : {b_std_tps:6.1f} tok/s  (was 37.7 tok/s before static KV!)")
    print(f"  BTT v2.1 Draft-1L ( 6L)  : {b_1l_tps:6.1f} tok/s")
    print(f"  BTT v2.1 Speculative     : {b_spec_tps:6.1f} tok/s  (accept={stats['acceptance_rate']*100:.1f}%)")

    print("\n=== 2. Batched Long-Context Throughput (B=16, prompt=1024, gen=64) ===", flush=True)
    s6_b, s6_kv = bench_batched_decode(stock_6l, 16, 1024, 64, is_btt=False)
    s18_b, s18_kv = bench_batched_decode(stock_18l, 16, 1024, 64, is_btt=False)
    b3_b, b3_kv = bench_batched_decode(btt, 16, 1024, 64, is_btt=True, n_loops=3)
    b1_b, b1_kv = bench_batched_decode(btt, 16, 1024, 64, is_btt=True, n_loops=1)

    print(f"  Stock 6L  ( 6L): {s6_b:8.1f} tok/s | KV VRAM: {s6_kv:6.1f} MB")
    print(f"  Stock 18L (18L): {s18_b:8.1f} tok/s | KV VRAM: {s18_kv:6.1f} MB")
    print(f"  BTT v2.1  (18L): {b3_b:8.1f} tok/s | KV VRAM: {b3_kv:6.1f} MB  ({s18_kv/b3_kv:.1f}x smaller KV!)")
    print(f"  BTT v2.1  ( 6L): {b1_b:8.1f} tok/s | KV VRAM: {b1_kv:6.1f} MB  ({s6_kv/b1_kv:.1f}x smaller KV!)")


if __name__ == "__main__":
    main()
