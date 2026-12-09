# Copyright (c) 2026 Talmeez Ahmad
"""Optimized throughput benchmark for Universe-LM v5 MoE (1.05B & 2.96B) with grad_accum & fast grad_bits."""
import gc
import time
import torch
from btt.attention import UniverseV5Config, UniverseV5Model
from btt.optim import BTTAdam


def bench_opt(name, cfg, bs=4, grad_accum=4, seq_len=1024):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        m = UniverseV5Model(cfg).to("cuda", dtype=torch.bfloat16)
        opt = BTTAdam(m.parameters(), lr=1e-4, momentum_bits=4)
        nu = m.count_parameters()
        na = m.count_active_parameters()
        ne = m.count_effective_parameters()
        x = torch.randint(0, cfg.vocab_size, (bs, seq_len), device="cuda")
        y = torch.randint(0, cfg.vocab_size, (bs, seq_len), device="cuda")

        # Warmup 1 full optimizer step
        for _ in range(grad_accum):
            _, loss, _ = m(x, targets=y)
            (loss / grad_accum).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        # Measure 1 full optimizer step (grad_accum micro-batches)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fwd_t = 0.0
        bwd_t = 0.0
        for _ in range(grad_accum):
            tf0 = time.perf_counter()
            _, loss, _ = m(x, targets=y)
            torch.cuda.synchronize()
            tf1 = time.perf_counter()
            (loss / grad_accum).backward()
            torch.cuda.synchronize()
            tf2 = time.perf_counter()
            fwd_t += tf1 - tf0
            bwd_t += tf2 - tf1
        to0 = time.perf_counter()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        opt_t = time.perf_counter() - to0
        tot = time.perf_counter() - t0

        tokens = bs * grad_accum * seq_len
        tps = tokens / tot
        peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(
            f"  [{name}] {nu/1e9:.2f}B uniq ({na/1e6:.0f}M act) / {ne/1e9:.2f}B eff | "
            f"bs={bs}x{grad_accum} ({tokens} tok/step) | "
            f"TOTAL={tot:.2f}s -> {tps:.0f} tok/s | "
            f"fwd={fwd_t:.2f}s bwd={bwd_t:.2f}s opt={opt_t:.2f}s | peak={peak:.0f} MB",
            flush=True,
        )
        del m, opt, x, y, loss
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"  [{name}] OOM", flush=True)
        else:
            raise


def main():
    print("=== OPTIMIZED UNIVERSE-LM v5 MoE THROUGHPUT (ZERO PINNED RAM, 100% PURE GPU VRAM) ===", flush=True)
    # 1.05B MoE: with grad_bits=16 (raw BF16 grads -> 0 quant overhead!)
    c1b_bf16g = UniverseV5Config(
        vocab_size=8192, d_model=1536, n_heads=12, d_nope=96, d_rope=32, d_v=128,
        d_latent=192, d_q_latent=384, d_ff=2048, n_experts=8, n_experts_active=2,
        n_unique_layers=13, n_loops=3, max_seq_len=1024,
        grad_checkpoint=True, lm_head_chunk_size=128, use_int8_weights=True, grad_bits=16,
    )
    bench_opt("1.05B MoE (BF16-grad)", c1b_bf16g, bs=4, grad_accum=4, seq_len=1024)
    bench_opt("1.05B MoE (BF16-grad)", c1b_bf16g, bs=8, grad_accum=2, seq_len=1024)

    # 2.96B MoE: fast BF16-native INT4-grad (zero FP32 cast, zero RNG!)
    c3b_i4g = UniverseV5Config(
        vocab_size=8192, d_model=2048, n_heads=16, d_nope=96, d_rope=32, d_v=128,
        d_latent=256, d_q_latent=512, d_ff=2560, n_experts=8, n_experts_active=2,
        n_unique_layers=22, n_loops=3, max_seq_len=1024,
        grad_checkpoint=True, lm_head_chunk_size=128, use_int8_weights=True, grad_bits=4,
    )
    bench_opt("2.96B MoE (Fast INT4-grad)", c3b_i4g, bs=2, grad_accum=4, seq_len=1024)
    bench_opt("2.96B MoE (Fast INT4-grad)", c3b_i4g, bs=4, grad_accum=2, seq_len=1024)


if __name__ == "__main__":
    main()
