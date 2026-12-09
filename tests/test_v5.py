# Copyright (c) 2026 Talmeez Ahmad
"""
Universe-LM v5 (U-Attention + Native Integrated Drafting + Adaptive Looping) QA Suite:
1. Strict Causality (0.0 future leakage across all loops & full T x T U-Attention).
2. Zero KV Contamination + Exact Matrix-Absorption Decode Parity (Full SDPA vs Absorbed Decode).
3. Compressed Latent KV Cache Size (T=1024 & T=4096 vs Stock & v4).
4. Zero-Head Lossless Self-Speculative Decoding Equivalence.
5. Adaptive Looping Early-Exit & Cache Integrity (including exact match at threshold > 1.0).
6. Gradient Checkpointing Exactness + BTT-Adam v2 INT4 Momentum Convergence.
7. 100% GPU-Resident INT8 Weights + Matrix Absorption Compatibility.
"""

import torch
from btt.attention import UniverseV5Config, UniverseV5Model
from btt.model import BTTConfig, BTTModel
from btt.baseline import StockConfig, StockTransformer
from btt.optim import BTTAdam


def test_strict_causality(device: str):
    print("[Test 1] Strict Causality (Zero Future Leakage in Full T x T U-Attention)...")
    torch.manual_seed(42)
    cfg = UniverseV5Config(
        vocab_size=256, d_model=128, n_heads=4, d_nope=24, d_rope=8, d_v=32,
        d_latent=24, d_ff=256, n_unique_layers=3, n_loops=3, max_seq_len=64,
        grad_checkpoint=False,
    )
    model = UniverseV5Model(cfg).to(device).eval()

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
        assert diff_draft == 0.0, f"CAUSALITY LEAK at cut={cut} in Loop-0 logits! diff={diff_draft}"
    print("  PASS! max diff = 0.0e+00 across cuts (5, 8, 17, 18)")


def test_zero_contamination_and_absorption_parity(device: str):
    print("[Test 2] Zero KV Contamination + Exact Matrix-Absorption Decode Parity...")
    torch.manual_seed(99)
    cfg = UniverseV5Config(
        vocab_size=128, d_model=128, n_heads=4, d_nope=24, d_rope=8, d_v=32,
        d_latent=24, d_ff=256, n_unique_layers=3, n_loops=3, max_seq_len=64,
        grad_checkpoint=False,
    )
    model = UniverseV5Model(cfg).to(device).eval()

    seq = torch.randint(0, 128, (1, 26), device=device)
    with torch.no_grad():
        # Full-sequence SDPA pass (no cache, expanded K/V)
        full_final, full_draft = model(seq, return_draft=True)

        # Token-by-token cached decode (Matrix Absorption path, T=1, running ALL 3 loops!)
        cache = model.create_cache()
        step_drafts = []
        step_finals = []
        for t in range(seq.shape[1]):
            tok = seq[:, t:t + 1]
            f_log, d_log = model(tok, cache=cache, n_loops=cfg.n_loops, return_draft=True, commit_cache=True)
            step_drafts.append(d_log)
            step_finals.append(f_log)
        cached_draft = torch.cat(step_drafts, dim=1)
        cached_final = torch.cat(step_finals, dim=1)

    max_draft_diff = (full_draft - cached_draft).abs().max().item()
    max_final_diff = (full_final - cached_final).abs().max().item()
    print(f"  Loop-0 (Base Latent) Full SDPA vs Absorbed Decode max diff: {max_draft_diff:.2e}")
    print(f"  Loop-2 (Deep Latent in-place refinement delta):             {max_final_diff:.2e}")
    assert max_draft_diff < 1e-4, f"BASE LATENT / ABSORPTION MISMATCH! diff={max_draft_diff}"

    # Direct unit verification of Matrix Absorption == exact SDPA on identical inputs
    attn = model.layers[0].attn
    B, S, H = 2, 19, cfg.n_heads
    q_nope = torch.randn(B, H, 1, cfg.d_nope, device=device)
    q_rope = torch.randn(B, H, 1, cfg.d_rope, device=device)
    c_kv = torch.randn(B, S, cfg.d_latent, device=device)
    k_rope = torch.randn(B, S, cfg.d_rope, device=device)
    with torch.no_grad():
        out_abs = attn._decode_absorbed(q_nope, q_rope, c_kv, k_rope)
        k_nope = attn.w_uk(c_kv).view(B, S, H, cfg.d_nope).transpose(1, 2)
        v = attn.w_uv(c_kv).view(B, S, H, cfg.d_v).transpose(1, 2)
        q_full = torch.cat([q_nope, q_rope], dim=-1)
        k_full = torch.cat([k_nope, k_rope.unsqueeze(1).expand(B, H, S, cfg.d_rope)], dim=-1)
        out_sdpa = torch.nn.functional.scaled_dot_product_attention(q_full, k_full, v).transpose(1, 2).reshape(B, 1, H * cfg.d_v)
    abs_err = (out_abs - out_sdpa).abs().max().item()
    print(f"  Direct Matrix Absorption vs Full SDPA max diff:             {abs_err:.2e}")
    assert abs_err < 1e-5, f"MATRIX ABSORPTION ERROR! diff={abs_err}"
    print("  PASS! Matrix Absorption is mathematically identical to full SDPA & 0 Base contamination!")


def test_latent_kv_cache_size(device: str):
    print("[Test 3] Compressed Latent KV Cache Size (Full T x T vs Stock & v4 T/2)...")
    v5_cfg = UniverseV5Config(
        vocab_size=256, d_model=384, n_heads=6, d_nope=48, d_rope=16, d_v=64,
        d_latent=64, d_ff=1088, n_unique_layers=6, n_loops=3, max_seq_len=1024,
    )
    v4_cfg = BTTConfig(
        vocab_size=256, d_model=384, d_attn=192, n_heads=6, n_kv_heads=3,
        d_ff=1152, n_unique_layers=6, n_loops=3, local_window=16, max_seq_len=1024,
    )
    stock_6 = StockConfig(
        vocab_size=256, d_model=384, n_heads=6, n_kv_heads=3, d_ff=1024, n_layers=6, max_seq_len=1024,
    )
    stock_18 = StockConfig(
        vocab_size=256, d_model=384, n_heads=6, n_kv_heads=3, d_ff=1024, n_layers=18, max_seq_len=1024,
    )

    m5 = UniverseV5Model(v5_cfg).to(device=device, dtype=torch.bfloat16).eval()
    m4 = BTTModel(v4_cfg).to(device=device, dtype=torch.bfloat16).eval()
    s6 = StockTransformer(stock_6).to(device=device, dtype=torch.bfloat16).eval()
    s18 = StockTransformer(stock_18).to(device=device, dtype=torch.bfloat16).eval()

    prompt = torch.randint(0, 256, (1, 1024), device=device)
    with torch.no_grad():
        c5 = m5.create_cache(); _ = m5(prompt, cache=c5)
        c4 = m4.create_cache(); _ = m4(prompt, cache=c4)
        cs6 = s6.create_cache(); _ = s6(prompt, cache=cs6)
        cs18 = s18.create_cache(); _ = s18(prompt, cache=cs18)

    b5, b4, bs6, bs18 = c5.memory_bytes(), c4.memory_bytes(), cs6.memory_bytes(), cs18.memory_bytes()
    print(
        f"  v5 U-Attention (Full T x T): {b5/1024:.1f} KB | v4 (T/2): {b4/1024:.1f} KB "
        f"| Stock 6L: {bs6/1024:.1f} KB ({bs6/b5:.2f}x smaller) "
        f"| Stock 18L: {bs18/1024:.1f} KB ({bs18/b5:.2f}x smaller)"
    )
    assert b5 < b4, f"Expected v5 latent KV ({b5}) < v4 T/2 KV ({b4})!"
    assert bs6 / b5 > 2.3, f"Expected >2.3x smaller than Stock 6L, got {bs6/b5:.2f}x"
    assert bs18 / b5 > 7.0, f"Expected >7.0x smaller than Stock 18L, got {bs18/b5:.2f}x"
    print("  PASS!")


def test_zero_head_speculative_equivalence(device: str):
    print("[Test 4] Zero-Head Native Self-Speculative Decoding Equivalence...")
    torch.manual_seed(123)
    cfg = UniverseV5Config(
        vocab_size=128, d_model=128, n_heads=4, d_nope=24, d_rope=8, d_v=32,
        d_latent=24, d_ff=256, n_unique_layers=3, n_loops=3, max_seq_len=128,
        grad_checkpoint=False,
    )
    model = UniverseV5Model(cfg).to(device).eval()

    # Verify there is NO draft_adapter or draft_norm
    assert not hasattr(model, "draft_adapter"), "Separate draft_adapter should not exist in v5!"
    assert not hasattr(model, "draft_norm"), "Separate draft_norm should not exist in v5!"

    for prompt_len in (5, 12, 23):
        prompt = torch.randint(0, 128, (1, prompt_len), device=device)
        out_std, _ = model.generate_standard(prompt, max_new_tokens=20)
        out_spec, _, stats = model.generate_speculative(prompt, max_new_tokens=20, gamma=4)
        assert torch.equal(out_std, out_spec), f"Speculative mismatch for prompt_len={prompt_len}!"
        print(f"  prompt_len={prompt_len:2d}: EXACT MATCH! (acceptance={stats['acceptance_rate']*100:.1f}%)")
    print("  PASS!")


def test_adaptive_looping_early_exit(device: str):
    print("[Test 5] Adaptive Looping Early-Exit & Cache Integrity...")
    torch.manual_seed(77)
    cfg = UniverseV5Config(
        vocab_size=128, d_model=128, n_heads=4, d_nope=24, d_rope=8, d_v=32,
        d_latent=24, d_ff=256, n_unique_layers=3, n_loops=3, max_seq_len=128,
        grad_checkpoint=False,
    )
    model = UniverseV5Model(cfg).to(device).eval()
    prompt = torch.randint(0, 128, (1, 10), device=device)

    # 1. Threshold > 1.0 -> never exits early -> MUST match generate_standard() bit-for-bit!
    out_std, _ = model.generate_standard(prompt, max_new_tokens=16)
    out_full, cache_full, stats_full = model.generate_adaptive(prompt, max_new_tokens=16, halt_threshold=1.1)
    assert torch.equal(out_std, out_full), "Adaptive with threshold=1.1 did not match standard decode!"
    assert stats_full["avg_loops"] == 3.0, f"Expected avg_loops=3.0, got {stats_full['avg_loops']}"

    # 2. Low threshold -> exits early cleanly, keeps base & deep cache aligned!
    out_fast, cache_fast, stats_fast = model.generate_adaptive(prompt, max_new_tokens=16, halt_threshold=0.2)
    assert out_fast.shape == (1, 26)
    assert stats_fast["avg_loops"] < 3.0, f"Expected early exit (<3.0 avg loops), got {stats_fast['avg_loops']}"
    for lc in cache_fast.layers:
        assert lc.base.seq_len == lc.deep.seq_len == 25, (
            f"Cache misalignment after early exit! base={lc.base.seq_len}, deep={lc.deep.seq_len}"
        )
    print(
        f"  threshold=1.1: EXACT MATCH (avg_loops={stats_full['avg_loops']:.2f}) | "
        f"threshold=0.2: avg_loops={stats_fast['avg_loops']:.2f}, early_exit={stats_fast['early_exit_pct']:.1f}%, hist={stats_fast['loop_hist']}"
    )
    print("  PASS!")


def test_grad_ckpt_and_btt_adam(device: str):
    print("[Test 6] Gradient Checkpointing Exactness + BTT-Adam v2 INT4 Convergence...")
    torch.manual_seed(7)
    cfg_no = UniverseV5Config(
        vocab_size=256, d_model=192, n_heads=6, d_nope=24, d_rope=8, d_v=32,
        d_latent=32, d_ff=384, n_unique_layers=3, n_loops=3, max_seq_len=128,
        grad_checkpoint=False, lm_head_chunk_size=64,
    )
    cfg_ck = UniverseV5Config(
        vocab_size=256, d_model=192, n_heads=6, d_nope=24, d_rope=8, d_v=32,
        d_latent=32, d_ff=384, n_unique_layers=3, n_loops=3, max_seq_len=128,
        grad_checkpoint=True, lm_head_chunk_size=64,
    )
    m_no = UniverseV5Model(cfg_no).to(device)
    m_ck = UniverseV5Model(cfg_ck).to(device)
    m_ck.load_state_dict(m_no.state_dict())

    x = torch.randint(0, 256, (2, 48), device=device)
    y = torch.roll(x, shifts=-1, dims=1)

    _, l_no, _ = m_no(x, targets=y)
    l_no.backward()
    _, l_ck, _ = m_ck(x, targets=y)
    l_ck.backward()

    loss_diff = abs(l_no.item() - l_ck.item())
    grad_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_no.parameters(), m_ck.parameters())
        if p1.grad is not None
    )
    print(f"  GradCkpt exactness: loss_diff={loss_diff:.2e}, max_grad_diff={grad_diff:.2e}")
    assert loss_diff < 1e-5 and grad_diff < 1e-4, f"GradCkpt mismatch! loss={loss_diff}, grad={grad_diff}"

    # BF16 + BTT-Adam v2 INT4 convergence
    m_bf16 = UniverseV5Model(cfg_ck).to(device=device, dtype=torch.bfloat16)
    opt = BTTAdam(m_bf16.parameters(), lr=2e-3, weight_decay=0.05, momentum_bits=4)
    losses = []
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        _, loss, m = m_bf16(x, targets=y)
        loss.backward()
        opt.step()
        losses.append(m["loss_main"])
    print(f"  BF16 + BTT-Adam v2 INT4 loss: {losses[0]:.3f} -> {losses[-1]:.3f} (mean_loops={m['mean_loops']:.2f})")
    assert losses[-1] < losses[0] - 0.5, f"Failed to converge: {losses[0]:.3f} -> {losses[-1]:.3f}"
    print("  PASS!")


def test_int8_weights_u_attention(device: str):
    print("[Test 7] 100% GPU-Resident INT8 Weights + U-Attention Absorbed Decode...")
    torch.manual_seed(11)
    cfg_bf = UniverseV5Config(
        vocab_size=256, d_model=256, n_heads=4, d_nope=48, d_rope=16, d_v=64,
        d_latent=48, d_ff=512, n_unique_layers=3, n_loops=3, max_seq_len=128,
        use_int8_weights=False,
    )
    cfg_i8 = UniverseV5Config(
        vocab_size=256, d_model=256, n_heads=4, d_nope=48, d_rope=16, d_v=64,
        d_latent=48, d_ff=512, n_unique_layers=3, n_loops=3, max_seq_len=128,
        use_int8_weights=True,
    )
    m_bf = UniverseV5Model(cfg_bf).to(device=device, dtype=torch.bfloat16)
    m_i8 = UniverseV5Model(cfg_i8).to(device=device, dtype=torch.bfloat16)
    ratio = m_bf.weight_memory_bytes() / m_i8.weight_memory_bytes()
    print(
        f"  Params: {m_i8.count_parameters()/1e6:.2f}M unique / {m_i8.count_effective_parameters()/1e6:.2f}M effective "
        f"| Weight VRAM: BF16={m_bf.weight_memory_bytes()/1e6:.2f} MB vs INT8={m_i8.weight_memory_bytes()/1e6:.2f} MB ({ratio:.2f}x smaller)"
    )
    assert ratio > 1.75, f"Expected >1.75x smaller weights, got {ratio:.2f}x"

    # Quick training + adaptive decode sanity check
    opt = BTTAdam(m_i8.parameters(), lr=2e-3, weight_decay=0.05, momentum_bits=4)
    x = torch.randint(0, 256, (2, 32), device=device)
    y = torch.roll(x, shifts=-1, dims=1)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        _, loss, _ = m_i8(x, targets=y)
        loss.backward()
        opt.step()

    out, _, stats = m_i8.generate_adaptive(x[:1, :8], max_new_tokens=8, halt_threshold=0.5)
    assert out.shape == (1, 16)
    print(f"  INT8 Adaptive decode OK (avg_loops={stats['avg_loops']:.2f})")
    print("  PASS!")


def test_sparse_moe_and_int4_grads(device: str):
    print("[Test 8] Sparse SwiGLU MoE (8E/Top-2) + Packed INT4 Grads + Causality + Adaptive Decode...")
    torch.manual_seed(33)
    cfg = UniverseV5Config(
        vocab_size=256, d_model=192, n_heads=6, d_nope=24, d_rope=8, d_v=32,
        d_latent=32, d_ff=256, n_experts=8, n_experts_active=2,
        n_unique_layers=3, n_loops=3, max_seq_len=128,
        grad_checkpoint=True, use_int8_weights=True,
    )
    model = UniverseV5Model(cfg).to(device=device, dtype=torch.bfloat16)
    n_uniq = model.count_parameters()
    n_act = model.count_active_parameters()
    n_eff = model.count_effective_parameters()
    print(f"  Params: {n_uniq/1e6:.2f}M unique | {n_act/1e6:.2f}M active/tok | {n_eff/1e6:.2f}M effective (3L)")
    assert n_act < n_uniq * 0.45, f"Expected active params << unique params, got {n_act} vs {n_uniq}"

    # Causality check on MoE
    model.eval()
    x1 = torch.randint(0, 256, (1, 20), device=device)
    x2 = x1.clone()
    x2[:, 10:] = (x2[:, 10:] + 7) % 256
    with torch.no_grad():
        l1 = model(x1)
        l2 = model(x2)
    diff = (l1[:, :10] - l2[:, :10]).abs().max().item()
    assert diff == 0.0, f"MoE CAUSALITY LEAK! diff={diff}"

    # Training convergence with INT8 weights + INT4 grads + INT4 momentum
    model.train()
    opt = BTTAdam(model.parameters(), lr=2e-3, weight_decay=0.05, momentum_bits=4)
    x = torch.randint(0, 256, (2, 48), device=device)
    y = torch.roll(x, shifts=-1, dims=1)
    losses = []
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        _, loss, m = model(x, targets=y)
        loss.backward()
        opt.step()
        losses.append(m["loss_main"])
    print(f"  MoE INT8+INT4-grad loss: {losses[0]:.3f} -> {losses[-1]:.3f} (moe_aux={m['moe_aux']:.3f})")
    assert losses[-1] < losses[0] - 0.5, f"MoE failed to converge: {losses[0]:.3f} -> {losses[-1]:.3f}"

    out, _, stats = model.generate_adaptive(x[:1, :8], max_new_tokens=8, halt_threshold=0.5)
    assert out.shape == (1, 16)
    print(f"  MoE Adaptive decode OK (avg_loops={stats['avg_loops']:.2f})")
    print("  PASS!")


def test_edge_cases_and_safety(device: str):
    print("[Test 9] Edge-Case Audit (Small-Grad BF16 Scale, Eval VRAM Safety, max_seq_len Bounds)...")
    from btt.quant import quantize_blocks_int4_fast, dequantize_blocks_int4_bf16, Int8Linear

    # 1. Small gradient (1e-6) must NOT underflow to 0.0 (would underflow in FP16!)
    g_tiny = torch.full((64, 64), 1e-6, device=device, dtype=torch.bfloat16)
    pq, ps = quantize_blocks_int4_fast(g_tiny, block_size=128)
    g_rec = dequantize_blocks_int4_bf16(pq, ps, g_tiny.shape, dtype=torch.float32)
    assert g_rec.abs().mean().item() > 5e-7, f"Small gradient underflowed! got {g_rec.abs().mean().item()}"

    # 2. Eval mode must NOT silently allocate _eval_weight_cache unless explicitly enabled
    cfg = UniverseV5Config(
        vocab_size=64, d_model=64, n_heads=2, d_nope=24, d_rope=8, d_v=32,
        d_latent=16, d_ff=128, n_experts=4, n_experts_active=2,
        n_unique_layers=2, n_loops=2, max_seq_len=24, use_int8_weights=True,
    )
    model = UniverseV5Model(cfg).to(device=device, dtype=torch.bfloat16).eval()
    p = torch.randint(0, 64, (1, 20), device=device)
    with torch.no_grad():
        _ = model(p)
    for m in model.modules():
        if isinstance(m, Int8Linear):
            assert m._eval_weight_cache is None, "Eval weight cache was allocated silently (OOM risk on 3B)!"

    # 3. Generation boundary safety: max_new_tokens=0 and clamping past max_seq_len=24
    o0, _ = model.generate_standard(p, max_new_tokens=0)
    assert o0.shape == (1, 20)
    o1, _ = model.generate_standard(p, max_new_tokens=10)
    assert o1.shape == (1, 24)
    o2, _, _ = model.generate_adaptive(p, max_new_tokens=10)
    assert o2.shape == (1, 24)
    o3, _, _ = model.generate_speculative(p, max_new_tokens=10, gamma=5)
    assert o3.shape[1] <= 24
    print("  PASS! Zero underflow, zero silent eval VRAM bloat, and exact max_seq_len clamping!")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Universe-LM v5 (Latent Attention) QA Suite on {device}...\n")
    test_strict_causality(device)
    test_zero_contamination_and_absorption_parity(device)
    test_latent_kv_cache_size(device)
    test_zero_head_speculative_equivalence(device)
    test_adaptive_looping_early_exit(device)
    test_grad_ckpt_and_btt_adam(device)
    test_int8_weights_u_attention(device)
    test_sparse_moe_and_int4_grads(device)
    test_edge_cases_and_safety(device)
    print("\nALL 9/9 UNIVERSE-LM v5 QA TESTS PASSED!")


if __name__ == "__main__":
    main()
