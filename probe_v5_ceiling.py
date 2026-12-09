# Copyright (c) 2026 Talmeez Ahmad
"""
Universe-LM v5 (Full T x T Compressed Latent Attention + Adaptive Looping)
Live 8 GB RTX 4060 Ti Trainable Parameter Ceiling Probe
(100% GPU-Resident, Zero PCIe Offloading):
  - Full T x T Compressed Latent Attention (d_latent = d_model // 8, d_rope = 32)
  - Native Integrated Drafting + Adaptive Looping (zero separate draft head)
  - 128-Token Chunked LM-Head Cross-Entropy
  - BTT-Adam v2 (Packed INT4 Momentum, ~0.52 B/param)
  - GPU-Resident Int8Linear Weights (1 B/param)

Tests both:
  Part A: Apples-to-apples max ceiling vs v4 (seq_len=256, bs=1, n_loops=3) up to 2.5B+ unique / 7.5B+ effective!
  Part B: Practical fast-training sweet spots at seq_len=512 and seq_len=1024 (strictly < 6.2 GB VRAM, zero WDDM spillover).
"""

import gc
import time
import torch
from btt.attention import UniverseV5Config, UniverseV5Model
from btt.optim import BTTAdam


def probe_v5(
    d_model: int,
    n_layers: int,
    d_ff: int,
    use_int8: bool,
    seq_len: int = 256,
    batch_size: int = 1,
    n_loops: int = 3,
    n_experts: int = 1,
    n_experts_active: int = 2,
    vocab: int = 8192,
):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        n_heads = d_model // 128
        d_rope = 32
        d_nope = 96
        d_v = 128
        d_latent = d_model // 8
        d_q_latent = d_model // 4

        cfg = UniverseV5Config(
            vocab_size=vocab,
            d_model=d_model,
            n_heads=n_heads,
            d_nope=d_nope,
            d_rope=d_rope,
            d_v=d_v,
            d_latent=d_latent,
            d_q_latent=d_q_latent,
            d_ff=d_ff,
            n_experts=n_experts,
            n_experts_active=n_experts_active,
            n_unique_layers=n_layers,
            n_loops=n_loops,
            max_seq_len=max(1024, seq_len),
            grad_checkpoint=True,
            lm_head_chunk_size=128,
            use_int8_weights=use_int8,
        )
        m = UniverseV5Model(cfg).to("cuda", dtype=torch.bfloat16)
        opt = BTTAdam(m.parameters(), lr=1e-4, momentum_bits=4)
        n_uniq = m.count_parameters()
        n_act = m.count_active_parameters()
        n_eff = m.count_effective_parameters()
        w_mb = m.weight_memory_bytes() / (1024 ** 2)

        x = torch.randint(0, vocab, (batch_size, seq_len), device="cuda")
        y = torch.randint(0, vocab, (batch_size, seq_len), device="cuda")

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _, loss, _ = m(x, targets=y)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        step_s = time.perf_counter() - t0

        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        opt_mb = opt.state_memory_bytes() / (1024 ** 2)

        # Measure T=1024 KV cache size
        m.eval()
        with torch.no_grad():
            p1024 = torch.randint(0, vocab, (1, 1024), device="cuda")
            c = m.create_cache()
            _ = m(p1024, cache=c)
            kv_mb = c.memory_bytes() / (1024 ** 2)
            del c, p1024

        del m, opt, x, y, loss
        return True, n_uniq, n_act, n_eff, w_mb, opt_mb, peak_mb, kv_mb, step_s
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            return False, 0, 0, 0, 0.0, 0.0, -1.0, 0.0, 0.0
        raise


def main():
    import sys
    if "--moe" in sys.argv:
        print("=== UNIVERSE-LM v5 SPARSE SwiGLU MoE (8E/Top-2) + INT8-W + INT4-M + INT4-GRAD (100% PURE GPU VRAM, ZERO PINNED RAM) ===", flush=True)
        moe_tests = [
            ("3.0B MoE @ seq=1024 bs=1", 2048, 22, 2560, 8, 2, 1024, 1, 3),
            ("3.5B MoE @ seq=1024 bs=1", 2048, 26, 2560, 8, 2, 1024, 1, 3),
            ("3.8B MoE @ seq=1024 bs=1", 2048, 28, 2560, 8, 2, 1024, 1, 3),
        ]
        for label, dm, nl, dff, ne, na, sl, bs, nlps in moe_tests:
            ok, nu, nact, neff, wmb, omb, peak, kvmb, dt = probe_v5(
                dm, nl, dff, True, seq_len=sl, batch_size=bs, n_loops=nlps, n_experts=ne, n_experts_active=na
            )
            if ok:
                print(
                    f"  [{label}] {dm}d {nl}Lx{nlps} ({ne}E/Top-{na}): OK | "
                    f"{nu/1e9:4.2f}B unique ({nact/1e6:5.1f}M active) / {neff/1e9:5.2f}B eff | "
                    f"w={wmb:5.0f} MB | opt={omb:4.0f} MB | peak={peak:5.0f} MB | "
                    f"KV(1024)={kvmb:4.1f} MB | step={dt:.2f}s",
                    flush=True,
                )
            else:
                print(f"  [{label}] {dm}d {nl}Lx{nlps} ({ne}E/Top-{na}): OOM", flush=True)
        return

    print("=== PART A: UNIVERSE-LM v5 LIVE 8 GB RTX 4060 Ti CEILING PROBE (seq_len=256, bs=1, 3 loops) ===", flush=True)
    ceiling_tests = [
        ("BF16 + INT4-m", 2048, 20, 6144, False),
        ("BF16 + INT4-m", 2048, 28, 6144, False),
        ("INT8 + INT4-m", 2048, 20, 6144, True),
        ("INT8 + INT4-m", 2048, 30, 6144, True),
        ("INT8 + INT4-m", 2560, 28, 7168, True),
        ("INT8 + INT4-m", 2560, 32, 7680, True),
        ("INT8 + INT4-m", 2560, 36, 7680, True),
    ]
    for label, dm, nl, dff, use_i8 in ceiling_tests:
        ok, nu, _, ne, wmb, omb, peak, kvmb, dt = probe_v5(dm, nl, dff, use_i8, seq_len=256, batch_size=1, n_loops=3)
        if ok:
            print(
                f"  [{label}] {dm}d {nl}Lx3: OK | "
                f"{nu/1e6:7.1f}M unique / {ne/1e9:4.2f}B eff | "
                f"w={wmb:5.0f} MB | opt={omb:4.0f} MB | peak={peak:5.0f} MB | "
                f"KV(1024)={kvmb:4.1f} MB | step={dt:.2f}s",
                flush=True,
            )
        else:
            print(f"  [{label}] {dm}d {nl}Lx3: OOM", flush=True)

    print("\n=== PART B: PRACTICAL FAST-TRAINING SWEET SPOTS (seq_len=512 & 1024, zero WDDM spillover target <6.2 GB) ===", flush=True)
    practical_tests = [
        ("1.0B-class @ seq=1024 bs=1", 2048, 20, 6144, True, 1024, 1, 3),
        ("1.4B-class @ seq=1024 bs=1", 2048, 30, 6144, True, 1024, 1, 3),
        ("1.9B-class @ seq=1024 bs=1", 2560, 28, 7168, True, 1024, 1, 3),
        ("2.3B-class @ seq=1024 bs=1", 2560, 32, 7680, True, 1024, 1, 3),
    ]
    for label, dm, nl, dff, use_i8, sl, bs, nlps in practical_tests:
        ok, nu, _, ne, wmb, omb, peak, kvmb, dt = probe_v5(dm, nl, dff, use_i8, seq_len=sl, batch_size=bs, n_loops=nlps)
        if ok:
            print(
                f"  [{label}] {dm}d {nl}Lx{nlps}: OK | "
                f"{nu/1e6:7.1f}M unique / {ne/1e9:4.2f}B eff | "
                f"w={wmb:5.0f} MB | opt={omb:4.0f} MB | peak={peak:5.0f} MB | "
                f"KV(1024)={kvmb:4.1f} MB | step={dt:.2f}s",
                flush=True,
            )
        else:
            print(f"  [{label}] {dm}d {nl}Lx{nlps}: OOM", flush=True)


if __name__ == "__main__":
    main()
