# Copyright (c) 2026 Talmeez Ahmad
"""
Universe-LM v4 — Live 8 GB RTX 4060 Ti Trainable Parameter Ceiling Probe
(100% GPU-Resident, Zero PCIe Offloading, Zero CPU Host Syncs):
  - Option B Anti-Contamination 2-Chunk KV Cache
  - 128-Token Chunked LM-Head Cross-Entropy
  - BTT-Adam v2 (Packed INT4 Momentum, ~0.52 B/param)
  - GPU-Resident Int8Linear Weights (1 B/param)
Tests all the way up to 2.0B+ UNIQUE / 6.0B+ EFFECTIVE parameters on ONE 8 GB GPU!
"""

import gc
import torch
from btt.model import BTTConfig, BTTModel
from btt.optim import BTTAdam


def probe_v4(d_model: int, n_layers: int, d_ff: int, use_int8: bool, vocab: int = 8192):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        cfg = BTTConfig(
            vocab_size=vocab,
            d_model=d_model,
            d_attn=d_model // 2,
            n_heads=max(8, d_model // 128),
            n_kv_heads=max(4, d_model // 256),
            d_ff=d_ff,
            n_unique_layers=n_layers,
            n_loops=3,
            local_window=16,
            max_seq_len=512,
            grad_checkpoint=True,
            lm_head_chunk_size=128,
            use_int8_weights=use_int8,
        )
        m = BTTModel(cfg).to("cuda", dtype=torch.bfloat16)
        opt = BTTAdam(m.parameters(), lr=1e-4, momentum_bits=4)
        n_uniq = m.count_parameters()
        n_eff = m.count_effective_parameters()
        w_mb = m.weight_memory_bytes() / (1024 ** 2)

        x = torch.randint(0, vocab, (1, 256), device="cuda")
        y = torch.randint(0, vocab, (1, 256), device="cuda")
        _, loss, _ = m(x, targets=y)
        loss.backward()
        opt.step()

        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        opt_mb = opt.state_memory_bytes() / (1024 ** 2)
        del m, opt, x, y, loss
        return True, n_uniq, n_eff, w_mb, opt_mb, peak_mb
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            return False, 0, 0, 0.0, 0.0, -1.0
        raise


def main():
    print("=== UNIVERSE-LM v4 LIVE 8 GB RTX 4060 Ti CEILING PROBE (100% GPU-RESIDENT) ===", flush=True)
    tests = [
        ("BF16 + INT4-m", 2048, 20, 6144, False),   # ~902M unique / ~2.68B eff
        ("BF16 + INT4-m", 2048, 26, 6144, False),   # ~1.16B unique / ~3.45B eff
        ("INT8 + INT4-m", 2048, 20, 6144, True),    # ~902M unique / ~2.68B eff
        ("INT8 + INT4-m", 2048, 30, 6144, True),    # ~1.34B unique / ~3.99B eff
        ("INT8 + INT4-m", 2560, 28, 7168, True),    # ~1.84B unique / ~5.48B eff
        ("INT8 + INT4-m", 2560, 32, 7680, True),    # ~2.22B unique / ~6.62B eff
    ]
    for label, dm, nl, dff, use_i8 in tests:
        ok, nu, ne, wmb, omb, peak = probe_v4(dm, nl, dff, use_i8)
        if ok:
            print(
                f"  [{label}] {dm}d {nl}Lx3: OK | "
                f"{nu/1e6:7.1f}M unique / {ne/1e9:4.2f}B effective | "
                f"weights={wmb:6.0f} MB | opt={omb:5.0f} MB | peak={peak:6.0f} MB",
                flush=True,
            )
        else:
            print(f"  [{label}] {dm}d {nl}Lx3: OOM", flush=True)


if __name__ == "__main__":
    main()
