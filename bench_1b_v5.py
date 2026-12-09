# Copyright (c) 2026 Talmeez Ahmad
"""Quick 30s throughput benchmark: 1B Dense vs 1B Sparse MoE (train tok/s + VRAM + inference tok/s)."""
import gc
import time
import torch
from btt.attention import UniverseV5Config, UniverseV5Model
from btt.optim import BTTAdam


def bench(label, cfg, bs_list, seq_len=1024):
    print(f"\n=== {label} ===", flush=True)
    for bs in bs_list:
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

            # Warmup 1 step + measure 2 steps
            _, loss, _ = m(x, targets=y)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(2):
                _, loss, _ = m(x, targets=y)
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 2.0
            tps = (bs * seq_len) / dt
            peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(
                f"  bs={bs} seq={seq_len}: {nu/1e6:.1f}M uniq ({na/1e6:.1f}M act) / {ne/1e9:.2f}B eff | "
                f"peak={peak:.0f} MB | {dt:.2f}s/step | train={tps:.0f} tok/s",
                flush=True,
            )

            # Quick inference speed on bs=1
            if bs == bs_list[0]:
                m.eval()
                p = torch.randint(0, cfg.vocab_size, (1, 64), device="cuda")
                with torch.no_grad():
                    _ = m.generate_adaptive(p, 8, halt_threshold=0.5)
                    torch.cuda.synchronize()
                    ti = time.perf_counter()
                    _, _, astats = m.generate_adaptive(p, 32, halt_threshold=0.5)
                    torch.cuda.synchronize()
                    inf_tps = 32.0 / (time.perf_counter() - ti)
                print(f"  inference (adaptive, avg_loops={astats['avg_loops']:.2f}): {inf_tps:.1f} tok/s", flush=True)

            del m, opt, x, y, loss
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  bs={bs} seq={seq_len}: OOM", flush=True)
            else:
                raise


def main():
    c_dense = UniverseV5Config(
        vocab_size=8192, d_model=2048, n_heads=16, d_nope=96, d_rope=32, d_v=128,
        d_latent=256, d_q_latent=512, d_ff=6144, n_experts=1,
        n_unique_layers=20, n_loops=3, max_seq_len=1024,
        grad_checkpoint=True, lm_head_chunk_size=128, use_int8_weights=True,
    )
    c_moe = UniverseV5Config(
        vocab_size=8192, d_model=1536, n_heads=12, d_nope=96, d_rope=32, d_v=128,
        d_latent=192, d_q_latent=384, d_ff=2048, n_experts=8, n_experts_active=2,
        n_unique_layers=13, n_loops=3, max_seq_len=1024,
        grad_checkpoint=True, lm_head_chunk_size=128, use_int8_weights=True,
    )
    bench("1B Dense (2048d 20Lx3)", c_dense, [1, 2, 4])
    bench("1B MoE 8E/Top-2 (1536d 13Lx3)", c_moe, [1, 2, 4])


if __name__ == "__main__":
    main()
