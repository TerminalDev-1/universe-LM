# Copyright (c) 2026 Talmeez Ahmad
"""
QA Verification Suite for BTT v2 (2x Compressed Attention + 16-tok Local Window
+ 2-to-1 Blended Long-Range KV + Per-Loop Checkpointing) & BTT-Adam:
1. Strict Causality Test (across both local-window and blended-pair boundaries).
2. Shared Compressed Blended KV Cache Size Test (~3.8x smaller than same-layer Stock,
   ~15x smaller than same-depth 4-loop Stock!).
3. Lossless Self-Speculative Decoding Equivalence Test (prompt_len < W and > W,
   even & odd boundaries).
4. BTT-Adam Optimizer Memory & BF16 Convergence with Per-Loop Checkpointing.
"""

import torch
from btt.model import BTTConfig, BTTModel
from btt.baseline import StockConfig, StockTransformer
from btt.optim import BTTAdam


def test_strict_causality(device: str):
    print("[Test 1] Strict Causality (Zero Future Leakage across Local + Blended)...")
    torch.manual_seed(42)
    cfg = BTTConfig(
        vocab_size=256, d_model=128, d_attn=64, n_heads=4, n_kv_heads=2,
        d_ff=256, n_unique_layers=3, n_loops=3, local_window=8, max_seq_len=64,
        grad_checkpoint=False,
    )
    model = BTTModel(cfg).to(device).eval()

    x1 = torch.randint(0, 256, (2, 33), device=device)
    for cut in (5, 8, 17, 18):  # Inside local window, at window edge, and deep in blended region
        x2 = x1.clone()
        x2[:, cut:] = (x2[:, cut:] + 13) % 256
        with torch.no_grad():
            logits1, draft1 = model(x1, return_draft=True)
            logits2, draft2 = model(x2, return_draft=True)
        diff_final = (logits1[:, :cut] - logits2[:, :cut]).abs().max().item()
        diff_draft = (draft1[:, :cut] - draft2[:, :cut]).abs().max().item()
        assert diff_final == 0.0, f"CAUSALITY LEAK at cut={cut} in final logits! diff={diff_final}"
        assert diff_draft == 0.0, f"CAUSALITY LEAK at cut={cut} in draft logits! diff={diff_draft}"
    print("  PASS! max diff = 0.0e+00 across cuts (5, 8, 17, 18)")


def test_kv_cache_savings(device: str):
    print("[Test 2] Shared 2x Compressed + 2-to-1 Blended KV Cache Size...")
    btt_cfg = BTTConfig(
        vocab_size=256, d_model=256, d_attn=128, n_heads=8, n_kv_heads=4,
        d_ff=512, n_unique_layers=4, n_loops=4, local_window=16, max_seq_len=1024,
    )
    stock_same_layers = StockConfig(
        vocab_size=256, d_model=256, n_heads=8, n_kv_heads=4,
        d_ff=512, n_layers=4, max_seq_len=1024,
    )
    stock_same_depth = StockConfig(
        vocab_size=256, d_model=256, n_heads=8, n_kv_heads=4,
        d_ff=512, n_layers=16, max_seq_len=1024,
    )

    btt = BTTModel(btt_cfg).to(device=device, dtype=torch.bfloat16).eval()
    s_small = StockTransformer(stock_same_layers).to(device=device, dtype=torch.bfloat16).eval()
    s_deep = StockTransformer(stock_same_depth).to(device=device, dtype=torch.bfloat16).eval()

    prompt = torch.randint(0, 256, (1, 1024), device=device)
    with torch.no_grad():
        b_cache = btt.create_cache()
        _ = btt(prompt, cache=b_cache)
        s_small_cache = s_small.create_cache()
        _ = s_small(prompt, cache=s_small_cache)
        s_deep_cache = s_deep.create_cache()
        _ = s_deep(prompt, cache=s_deep_cache)

    b_bytes = b_cache.memory_bytes()
    ss_bytes = s_small_cache.memory_bytes()
    sd_bytes = s_deep_cache.memory_bytes()
    ratio_layers = ss_bytes / b_bytes
    ratio_depth = sd_bytes / b_bytes
    print(
        f"  BTT v2 KV: {b_bytes/1024:.1f} KB | Stock (4L): {ss_bytes/1024:.1f} KB ({ratio_layers:.2f}x smaller) "
        f"| Stock (16L same depth): {sd_bytes/1024:.1f} KB ({ratio_depth:.2f}x smaller)"
    )
    assert ratio_layers > 3.7, f"Expected ~3.9x smaller vs same layers, got {ratio_layers:.2f}x"
    assert ratio_depth > 14.5, f"Expected ~15.5x smaller vs same depth, got {ratio_depth:.2f}x"
    print("  PASS!")


def test_speculative_equivalence(device: str):
    print("[Test 3] Lossless Self-Speculative Decoding Equivalence (Prompt < W & > W)...")
    torch.manual_seed(123)
    cfg = BTTConfig(
        vocab_size=128, d_model=128, d_attn=64, n_heads=4, n_kv_heads=2,
        d_ff=256, n_unique_layers=3, n_loops=3, local_window=8, max_seq_len=128,
        grad_checkpoint=False,
    )
    model = BTTModel(cfg).to(device).eval()

    for prompt_len in (6, 7, 16, 17):  # Both < W and > W, even & odd!
        prompt = torch.randint(0, 128, (1, prompt_len), device=device)
        out_std, _ = model.generate_standard(prompt, max_new_tokens=20)
        out_spec, _, stats = model.generate_speculative(prompt, max_new_tokens=20, gamma=4)
        assert torch.equal(out_std, out_spec), (
            f"Speculative mismatch for prompt_len={prompt_len}!\nstd:  {out_std}\nspec: {out_spec}"
        )
        print(f"  prompt_len={prompt_len:2d}: EXACT MATCH! (acceptance={stats['acceptance_rate']*100:.1f}%)")
    print("  PASS!")


def test_btt_adam_memory_and_convergence(device: str):
    print("[Test 4] BTT-Adam State Memory & BF16 Convergence (with Per-Loop Checkpointing)...")
    torch.manual_seed(7)
    cfg = BTTConfig(
        vocab_size=256, d_model=256, d_attn=128, n_heads=8, n_kv_heads=4,
        d_ff=512, n_unique_layers=4, n_loops=3, local_window=16, max_seq_len=128,
        grad_checkpoint=True,
    )
    m_btt_opt = BTTModel(cfg).to(device=device, dtype=torch.bfloat16)
    m_adamw = BTTModel(cfg).to(device=device, dtype=torch.float32)

    opt_btt = BTTAdam(m_btt_opt.parameters(), lr=1e-3, weight_decay=0.05)
    opt_adamw = torch.optim.AdamW(m_adamw.parameters(), lr=1e-3, weight_decay=0.05)

    x = torch.randint(0, 256, (4, 64), device=device)
    y = torch.roll(x, shifts=-1, dims=1)

    losses = []
    for _ in range(20):
        opt_btt.zero_grad()
        _, loss, _ = m_btt_opt(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_btt_opt.parameters(), 1.0)
        opt_btt.step()
        losses.append(loss.item())

    opt_adamw.zero_grad()
    _, l2, _ = m_adamw(x, targets=y)
    l2.backward()
    opt_adamw.step()

    btt_state_bytes = opt_btt.state_memory_bytes()
    adamw_state_bytes = sum(
        v.numel() * v.element_size()
        for st in opt_adamw.state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )
    ratio = adamw_state_bytes / max(1, btt_state_bytes)
    print(f"  BTT-Adam state: {btt_state_bytes/1e6:.2f} MB | Stock AdamW state: {adamw_state_bytes/1e6:.2f} MB ({ratio:.2f}x smaller!)")
    print(f"  BF16 checkpointed overfit loss: {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert losses[-1] < losses[0] - 0.5, f"BTT-Adam failed to converge: {losses[0]} -> {losses[-1]}"
    assert ratio > 5.0, f"Expected >5x smaller optimizer state, got {ratio:.2f}x"
    print("  PASS!")


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running BTT v2 QA Suite on {dev}...\n")
    test_strict_causality(dev)
    test_kv_cache_savings(dev)
    test_speculative_equivalence(dev)
    test_btt_adam_memory_and_convergence(dev)
    print("\nALL 4 BTT v2 QA TESTS PASSED!")
