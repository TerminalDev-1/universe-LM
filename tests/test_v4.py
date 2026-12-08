# Copyright (c) 2026 Talmeez Ahmad
"""
Universe-LM v4 (BTT v4) QA Verification Suite:
1. Strict Causality (0.0 diff across local + blended + 2-chunk Base/Deep).
2. Zero KV Contamination (Loop-0 Draft Logits: Full-Sequence vs Token-by-Token Cached Decode).
3. Option B 2-Chunk KV Cache Size (~2x smaller than same-layer Stock, ~8x smaller than 4-loop same-depth Stock).
4. Lossless Self-Speculative Decoding Equivalence (prompt_len < W and > W, even & odd).
5. BTT-Adam v2 Packed INT4 Momentum (>12x smaller optimizer state than Stock FP32 AdamW) + BF16 Convergence.
6. 100% GPU-Resident Int8Linear Weight Memory (~2x smaller weights) + Clean Convergence.
"""

import torch
from btt.model import BTTConfig, BTTModel
from btt.baseline import StockConfig, StockTransformer
from btt.optim import BTTAdam


def test_strict_causality(device: str):
    print("[Test 1] Strict Causality (Zero Future Leakage across Local + Blended + 2-Chunk KV)...")
    torch.manual_seed(42)
    cfg = BTTConfig(
        vocab_size=256, d_model=128, d_attn=64, n_heads=4, n_kv_heads=2,
        d_ff=256, n_unique_layers=3, n_loops=3, local_window=8, max_seq_len=64,
        grad_checkpoint=False,
    )
    model = BTTModel(cfg).to(device).eval()

    x1 = torch.randint(0, 256, (2, 33), device=device)
    for cut in (5, 8, 17, 18):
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


def test_zero_kv_contamination(device: str):
    print("[Test 2] Zero KV Contamination (Train Full-Seq vs Token-by-Token Cached Decode Parity)...")
    torch.manual_seed(99)
    cfg = BTTConfig(
        vocab_size=128, d_model=128, d_attn=64, n_heads=4, n_kv_heads=2,
        d_ff=256, n_unique_layers=3, n_loops=3, local_window=8, max_seq_len=64,
        grad_checkpoint=False,
    )
    model = BTTModel(cfg).to(device).eval()

    seq = torch.randint(0, 128, (1, 26), device=device)
    with torch.no_grad():
        # Full-sequence pass (no cache)
        full_final, full_draft = model(seq, return_draft=True)

        # Token-by-token cached decode (where Loops 1 & 2 run and write to Deep KV on every step!)
        cache = model.create_cache()
        step_drafts = []
        for t in range(seq.shape[1]):
            tok = seq[:, t:t + 1]
            _, d_log = model(tok, cache=cache, n_loops=cfg.n_loops, return_draft=True, commit_cache=True)
            step_drafts.append(d_log)
        cached_draft = torch.cat(step_drafts, dim=1)

    max_draft_diff = (full_draft - cached_draft).abs().max().item()
    print(f"  Loop-0 Draft Logits max diff (Full-Seq vs Token-by-Token Cached Decode): {max_draft_diff:.2e}")
    assert max_draft_diff < 1e-4, f"KV CONTAMINATION DETECTED! Base KV was modified by deeper loops! diff={max_draft_diff}"
    print("  PASS! Base KV is 100% uncontaminated by deeper loops!")


def test_2chunk_kv_cache_size(device: str):
    print("[Test 3] Option B 2-Chunk KV Cache Size (Base KV + Deep KV)...")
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
    r_layers = ss_bytes / b_bytes
    r_depth = sd_bytes / b_bytes
    print(
        f"  v4 2-Chunk KV: {b_bytes/1024:.1f} KB | Stock (4L): {ss_bytes/1024:.1f} KB ({r_layers:.2f}x smaller) "
        f"| Stock (16L same depth): {sd_bytes/1024:.1f} KB ({r_depth:.2f}x smaller)"
    )
    assert r_layers > 1.85, f"Expected ~1.97x smaller vs same layers, got {r_layers:.2f}x"
    assert r_depth > 7.5, f"Expected ~7.88x smaller vs same depth, got {r_depth:.2f}x"
    print("  PASS!")


def test_speculative_equivalence(device: str):
    print("[Test 4] Lossless Self-Speculative Decoding Equivalence (2-Chunk KV)...")
    torch.manual_seed(123)
    cfg = BTTConfig(
        vocab_size=128, d_model=128, d_attn=64, n_heads=4, n_kv_heads=2,
        d_ff=256, n_unique_layers=3, n_loops=3, local_window=8, max_seq_len=128,
        grad_checkpoint=False,
    )
    model = BTTModel(cfg).to(device).eval()

    for prompt_len in (6, 7, 16, 17):
        prompt = torch.randint(0, 128, (1, prompt_len), device=device)
        out_std, _ = model.generate_standard(prompt, max_new_tokens=20)
        out_spec, _, stats = model.generate_speculative(prompt, max_new_tokens=20, gamma=4)
        assert torch.equal(out_std, out_spec), (
            f"Speculative mismatch for prompt_len={prompt_len}!\nstd:  {out_std}\nspec: {out_spec}"
        )
        print(f"  prompt_len={prompt_len:2d}: EXACT MATCH! (acceptance={stats['acceptance_rate']*100:.1f}%)")
    print("  PASS!")


def test_btt_adam_v2_int4_momentum(device: str):
    print("[Test 5] BTT-Adam v2 Packed INT4 Momentum (>12x Smaller Opt State) + Chunked Loss...")
    torch.manual_seed(7)
    cfg = BTTConfig(
        vocab_size=256, d_model=256, d_attn=128, n_heads=8, n_kv_heads=4,
        d_ff=512, n_unique_layers=4, n_loops=3, local_window=16, max_seq_len=128,
        grad_checkpoint=True, lm_head_chunk_size=128,
    )
    m_btt = BTTModel(cfg).to(device=device, dtype=torch.bfloat16)
    m_adamw = BTTModel(cfg).to(device=device, dtype=torch.float32)

    opt_btt = BTTAdam(m_btt.parameters(), lr=1e-3, weight_decay=0.05, momentum_bits=4)
    opt_adamw = torch.optim.AdamW(m_adamw.parameters(), lr=1e-3, weight_decay=0.05)

    x = torch.randint(0, 256, (4, 64), device=device)
    y = torch.roll(x, shifts=-1, dims=1)

    losses = []
    for _ in range(20):
        opt_btt.zero_grad()
        _, loss, _ = m_btt(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_btt.parameters(), 1.0)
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
    print(f"  BTT-Adam v2 (INT4 m) state: {btt_state_bytes/1e6:.2f} MB | Stock AdamW: {adamw_state_bytes/1e6:.2f} MB ({ratio:.2f}x smaller!)")
    print(f"  BF16 + chunked-loss overfit: {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert losses[-1] < losses[0] - 1.0, f"BTT-Adam v2 failed to converge: {losses[0]} -> {losses[-1]}"
    assert ratio > 12.0, f"Expected >12x smaller opt state with INT4 m, got {ratio:.2f}x"
    print("  PASS!")


def test_gpu_resident_int8_weights(device: str):
    print("[Test 6] 100% GPU-Resident Int8Linear Weights (~2x Smaller Weights) + Convergence...")
    torch.manual_seed(11)
    cfg_bf16 = BTTConfig(
        vocab_size=256, d_model=256, d_attn=128, n_heads=8, n_kv_heads=4,
        d_ff=512, n_unique_layers=4, n_loops=3, local_window=16, max_seq_len=128,
        grad_checkpoint=True, use_int8_weights=False,
    )
    cfg_int8 = BTTConfig(
        vocab_size=256, d_model=256, d_attn=128, n_heads=8, n_kv_heads=4,
        d_ff=512, n_unique_layers=4, n_loops=3, local_window=16, max_seq_len=128,
        grad_checkpoint=True, use_int8_weights=True,
    )
    m_bf16 = BTTModel(cfg_bf16).to(device=device, dtype=torch.bfloat16)
    m_int8 = BTTModel(cfg_int8).to(device=device, dtype=torch.bfloat16)

    w_bf16 = m_bf16.weight_memory_bytes()
    w_int8 = m_int8.weight_memory_bytes()
    ratio = w_bf16 / w_int8
    print(
        f"  Unique: {m_int8.count_parameters()/1e6:.2f}M / Eff: {m_int8.count_effective_parameters()/1e6:.2f}M | "
        f"INT8 weights: {w_int8/1e6:.2f} MB vs BF16: {w_bf16/1e6:.2f} MB ({ratio:.2f}x smaller!)"
    )

    opt = BTTAdam(m_int8.parameters(), lr=2e-3, weight_decay=0.05, momentum_bits=4)
    x = torch.randint(0, 256, (4, 64), device=device)
    y = torch.roll(x, shifts=-1, dims=1)
    losses = []
    for _ in range(25):
        opt.zero_grad()
        _, loss, _ = m_int8(x, targets=y)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    print(f"  GPU-resident INT8 weight overfit: {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert ratio > 1.75, f"Expected ~1.9x smaller weight VRAM with INT8 weights, got {ratio:.2f}x"
    assert losses[-1] < losses[0] - 1.0, f"INT8 weights failed to converge: {losses[0]} -> {losses[-1]}"
    print("  PASS!")


def test_reasoning_efforts_and_scale(device: str):
    print("[Test 7] 4 Reasoning Efforts (low/medium/high/max) + 250M & 750M Unique Scale Verification...")
    import gc
    torch.manual_seed(42)

    # 7a. Verify all 4 reasoning effort gears switch cleanly + exact spec parity on each!
    cfg_small = BTTConfig(
        vocab_size=128, d_model=128, d_attn=64, n_heads=4, n_kv_heads=2,
        d_ff=256, n_unique_layers=3, n_loops=4, local_window=8, max_seq_len=64,
        grad_checkpoint=False,
    )
    ms = BTTModel(cfg_small).to(device).eval()
    prompt = torch.randint(0, 128, (1, 14), device=device)
    for eff in ("low", "medium", "high", "max"):
        out_std, _ = ms.generate_standard(prompt, max_new_tokens=10, effort=eff)
        out_spec, _, st = ms.generate_speculative(prompt, max_new_tokens=10, gamma=4, effort=eff)
        assert torch.equal(out_std, out_spec), f"Effort '{eff}' speculative mismatch!"
    print("  4-gear effort switching (low=1L, medium=2L, high=3L, max=4L): EXACT MATCH on all 4!")
    del ms

    # 7b. Verify real train steps on BOTH 250M unique AND 750M unique (100% GPU-resident!)
    for label, dm, nl, dff, use_i8 in [
        ("Run 1 Target (~250M unique)", 1280, 15, 3584, True),
        ("Run 2 Target (~750M unique)", 2048, 18, 5632, True),
    ]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        cfg = BTTConfig(
            vocab_size=8192, d_model=dm, d_attn=dm // 2, n_heads=dm // 128, n_kv_heads=dm // 256,
            d_ff=dff, n_unique_layers=nl, n_loops=4, local_window=16, max_seq_len=512,
            grad_checkpoint=True, lm_head_chunk_size=128, use_int8_weights=use_i8,
        )
        m = BTTModel(cfg).to(device=device, dtype=torch.bfloat16)
        opt = BTTAdam(m.parameters(), lr=3e-4, momentum_bits=4)
        nu = m.count_parameters()
        ne_max = m.count_effective_parameters()
        ne_high = int(nu + (ne_max - nu) * (2.0 / 3.0))
        x = torch.randint(0, 8192, (1, 256), device=device)
        y = torch.randint(0, 8192, (1, 256), device=device)
        _, loss, _ = m(x, targets=y, effort="max")
        loss.backward()
        opt.step()
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        w_mb = m.weight_memory_bytes() / (1024 ** 2)
        o_mb = opt.state_memory_bytes() / (1024 ** 2)
        print(
            f"  {label}: {nu/1e6:.1f}M unique | ~{ne_high/1e6:.0f}M eff (high/3L) | ~{ne_max/1e9:.2f}B eff (max/4L) | "
            f"weights={w_mb:.0f} MB | opt={o_mb:.0f} MB | peak={peak_mb:.0f} MB"
        )
        assert peak_mb < 7500, f"Exceeded WDDM budget: {peak_mb:.0f} MB"
        del m, opt, x, y, loss
    print("  PASS!")


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Universe-LM v4 QA Suite on {dev}...\n")
    test_strict_causality(dev)
    test_zero_kv_contamination(dev)
    test_2chunk_kv_cache_size(dev)
    test_speculative_equivalence(dev)
    test_btt_adam_v2_int4_momentum(dev)
    test_gpu_resident_int8_weights(dev)
    test_reasoning_efforts_and_scale(dev)
    print("\nALL 7 UNIVERSE-LM v4 QA TESTS PASSED!")
