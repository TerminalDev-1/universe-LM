# Copyright (c) 2026 Talmeez Ahmad
"""
Live Parameter Ceiling Probe on gpupc (RTX 4060 Ti 8 GB) + Open DeepSeek-R1 Dataset Check.
Measures the ACTUAL trainable parameter ceiling of Stock Transformer + Stock AdamW
vs BTT v2.1 + BTT-Adam (native BF16 + per-loop checkpointing) on this exact 8 GB GPU.
"""

import gc
import torch
from btt.model import BTTConfig, BTTModel
from btt.baseline import StockConfig, StockTransformer
from btt.optim import BTTAdam


def try_train_step(kind: str, d_model: int, n_layers: int, d_ff: int, vocab: int = 8192):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        if kind == "stock":
            cfg = StockConfig(
                vocab_size=vocab, d_model=d_model, n_heads=max(8, d_model // 64),
                n_kv_heads=max(4, d_model // 128), d_ff=d_ff, n_layers=n_layers, max_seq_len=512
            )
            m = StockTransformer(cfg).to("cuda", dtype=torch.float32)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
            n_params = m.count_parameters()
            x = torch.randint(0, vocab, (1, 256), device="cuda")
            y = torch.randint(0, vocab, (1, 256), device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = m(x, targets=y)
            loss.backward()
            opt.step()
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            del m, opt, x, y, loss
            return True, n_params, peak_mb
        else:
            cfg = BTTConfig(
                vocab_size=vocab, d_model=d_model, d_attn=d_model // 2,
                n_heads=max(8, d_model // 128), n_kv_heads=max(4, d_model // 256),
                d_ff=d_ff, n_unique_layers=n_layers, n_loops=3, local_window=16,
                max_seq_len=512, grad_checkpoint=True,
            )
            m = BTTModel(cfg).to("cuda", dtype=torch.bfloat16)
            opt = BTTAdam(m.parameters(), lr=1e-4)
            n_params = m.count_parameters()
            x = torch.randint(0, vocab, (1, 256), device="cuda")
            y = torch.randint(0, vocab, (1, 256), device="cuda")
            _, loss, _ = m(x, targets=y)
            loss.backward()
            opt.step()
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            del m, opt, x, y, loss
            return True, n_params, peak_mb
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            return False, 0, -1.0
        raise


def main():
    print("=== LIVE 8 GB RTX 4060 Ti TRAINABLE PARAMETER CEILING PROBE ===", flush=True)
    stock_configs = [
        (1024, 12, 2816),  # ~170M
        (1280, 16, 3584),  # ~350M
        (1536, 16, 4096),  # ~480M
    ]
    for dm, nl, dff in stock_configs:
        ok, n, peak = try_train_step("stock", dm, nl, dff)
        print(f"  Stock + AdamW ({dm}d, {nl}L): {'OK' if ok else 'OOM'} | params={n/1e6:.1f}M | peak={peak:.0f} MB", flush=True)

    btt_configs = [
        (1024, 12, 3072),  # ~170M unique (~510M eff)
        (1536, 16, 4608),  # ~460M unique (~1.38B eff)
        (2048, 16, 5632),  # ~760M unique (~2.28B eff)
        (2048, 20, 6144),  # ~1.0B unique (~3.0B eff)
    ]
    for dm, nl, dff in btt_configs:
        ok, n, peak = try_train_step("btt", dm, nl, dff)
        print(f"  BTT + BTT-Adam ({dm}d, {nl}Lx3): {'OK' if ok else 'OOM'} | unique={n/1e6:.1f}M (eff={3*n/1e6:.1f}M) | peak={peak:.0f} MB", flush=True)

    print("\n=== CHECKING OPEN DEEPSEEK-R1 REASONING DATASETS ON HF ===", flush=True)
    from huggingface_hub import HfApi
    api = HfApi()
    candidates = [
        "bespokelabs/Bespoke-Stratos-17k",
        "open-thoughts/OpenThoughts-114k",
        "ServiceNow-AI/R1-Distill-SFT",
        "simplescaling/s1K-1.1",
    ]
    for repo in candidates:
        try:
            info = api.dataset_info(repo)
            print(f"  AVAILABLE: {repo} (gated={info.gated})", flush=True)
        except Exception as e:
            print(f"  UNAVAILABLE: {repo} ({e})", flush=True)


if __name__ == "__main__":
    main()
