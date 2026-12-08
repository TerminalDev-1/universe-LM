# Copyright (c) 2026 Talmeez Ahmad
"""
Experimental BTT v2 + BTT-Adam Training on Clean Session Text (data/session_clean.txt)
- Trains a compact 4,096-vocab BPE tokenizer directly on the clean text (falls back to GPT-2 or byte-level).
- Model: BTT v2 (2x Compressed Attention, 16-tok Local Window + 2-to-1 Blended KV,
  6 unique layers x 3 loops = 18 effective layers, Loop-1 Draft Head, ~22M unique params).
- Optimizer: BTT-Adam (native BF16, zero FP32 master weights, factored v, INT8 m, cautious updates).
- Evaluates validation loss/perplexity, VRAM, KV cache, speculative speedup, AND generates
  live sample responses to real prompts!
"""

import json
import math
import os
import time
import torch
import torch.nn.functional as F

from btt.model import BTTConfig, BTTModel
from btt.optim import BTTAdam


def build_or_load_tokenizer(text_path: str, vocab_size: int = 4096):
    tok_path = "data/session_bpe_4k.json"
    try:
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
        if os.path.exists(tok_path):
            tok = Tokenizer.from_file(tok_path)
        else:
            tok = Tokenizer(models.BPE(unk_token="<unk>"))
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tok.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=2,
                special_tokens=["<unk>", "<eos>"],
            )
            tok.train([text_path], trainer)
            tok.save(tok_path)
        encode = lambda s: tok.encode(s).ids
        decode = lambda ids: tok.decode(ids)
        return encode, decode, tok.get_vocab_size(), f"Custom BPE ({tok.get_vocab_size()} vocab)"
    except Exception as e:
        print(f"tokenizers unavailable ({e}), falling back to byte-level...", flush=True)
        encode = lambda s: list(s.encode("utf-8"))
        decode = lambda ids: bytes([max(0, min(255, i)) for i in ids]).decode("utf-8", errors="replace")
        return encode, decode, 256, "Byte-level (256 vocab)"


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: str, rng: torch.Generator):
    max_start = len(data) - seq_len - 1
    idx = torch.randint(0, max_start, (batch_size,), generator=rng)
    x = torch.stack([data[i:i + seq_len] for i in idx]).to(device, non_blocking=True)
    y = torch.stack([data[i + 1:i + 1 + seq_len] for i in idx]).to(device, non_blocking=True)
    return x, y


@torch.no_grad()
def evaluate(model: BTTModel, val_data: torch.Tensor, batch_size: int, seq_len: int, device: str, eval_batches: int = 12):
    model.eval()
    total_main = 0.0
    total_draft = 0.0
    max_start = max(1, len(val_data) - seq_len - 1)
    for i in range(eval_batches):
        xs, ys = [], []
        for b in range(batch_size):
            s = ((i * batch_size + b) * (seq_len // 2)) % max_start
            xs.append(val_data[s:s + seq_len])
            ys.append(val_data[s + 1:s + 1 + seq_len])
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        _, _, m = model(x, targets=y)
        total_main += m["loss_main"]
        total_draft += m["loss_draft_ce"]
    model.train()
    val_loss = total_main / eval_batches
    return {
        "val_loss": val_loss,
        "val_ppl": math.exp(min(20.0, val_loss)),
        "val_draft_loss": total_draft / eval_batches,
    }


@torch.no_grad()
def sample_generate(model: BTTModel, prompt_ids: torch.Tensor, max_new_tokens: int = 120, temp: float = 0.7, top_p: float = 0.9, rep_penalty: float = 1.08):
    model.eval()
    cache = model.create_cache()
    logits = model(prompt_ids, cache=cache, n_loops=model.cfg.n_loops, commit_cache=True)
    generated = prompt_ids[0].tolist()

    for _ in range(max_new_tokens):
        next_logits = logits[0, -1, :].float()
        # Mild repetition penalty over recent 64 tokens
        for tok_id in set(generated[-64:]):
            if next_logits[tok_id] > 0:
                next_logits[tok_id] /= rep_penalty
            else:
                next_logits[tok_id] *= rep_penalty
        next_logits = next_logits / max(1e-5, temp)
        probs = F.softmax(next_logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        mask = cum - sorted_probs > top_p
        sorted_probs[mask] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1e-12)
        pick = torch.multinomial(sorted_probs, 1)
        next_tok = sorted_idx[pick].view(1, 1)
        generated.append(next_tok.item())
        logits = model(next_tok, cache=cache, n_loops=model.cfg.n_loops, commit_cache=True)

    return generated[prompt_ids.shape[1]:]


def main():
    os.makedirs("runs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    device = "cuda"

    text_path = "data/session_clean.txt"
    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    encode, decode, vocab_size, tok_name = build_or_load_tokenizer(text_path, vocab_size=4096)
    all_ids = torch.tensor(encode(text), dtype=torch.long)
    split = int(0.90 * len(all_ids))
    train_data = all_ids[:split]
    val_data = all_ids[split:]
    print(f"Tokenizer: {tok_name} | Total tokens: {len(all_ids):,} (train={len(train_data):,}, val={len(val_data):,})", flush=True)

    # Experimental BTT v2 (~22M unique params = ~66M effective depth across 18 eff. layers!)
    cfg = BTTConfig(
        vocab_size=vocab_size,
        d_model=512,
        d_attn=256,          # 2x Compressed Attention with full RoPE positions!
        n_heads=8,           # head_dim = 32
        n_kv_heads=4,
        d_ff=1536,           # Reinvest saved attention params into SwiGLU MLP
        n_unique_layers=6,
        n_loops=3,           # 18 effective layers
        local_window=16,
        max_seq_len=1024,
        draft_ce_weight=0.10,
        draft_kl_weight=0.08,
        grad_checkpoint=True,
    )

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = BTTModel(cfg).to(device=device, dtype=torch.bfloat16)
    opt = BTTAdam(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1, cautious=True)
    n_params = model.count_parameters()
    print(f"BTT v2 Experimental | Unique params: {n_params/1e6:.2f}M | Effective layers: {cfg.n_unique_layers * cfg.n_loops} | Native BF16 + BTT-Adam", flush=True)

    steps = 500
    batch_size = 8
    seq_len = 512
    lr_max = 6e-4

    rng = torch.Generator()
    rng.manual_seed(2026)
    t0 = time.perf_counter()
    best_val = float("inf")

    model.train()
    for step in range(1, steps + 1):
        if step <= 40:
            cur_lr = lr_max * (step / 40.0)
        else:
            prog = (step - 40) / max(1, steps - 40)
            cur_lr = lr_max * (0.08 + 0.46 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x, y = get_batch(train_data, batch_size, seq_len, device, rng)
        opt.zero_grad(set_to_none=True)
        _, loss, m = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 50 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            eta = (elapsed / step) * (steps - step)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            val_str = ""
            if step % 100 == 0 or step == steps:
                vm = evaluate(model, val_data, batch_size=4, seq_len=seq_len, device=device)
                val_str = f" | val_loss={vm['val_loss']:.3f} (ppl={vm['val_ppl']:.2f})"
                if vm["val_loss"] < best_val:
                    best_val = vm["val_loss"]
                    torch.save({"cfg": cfg.__dict__, "model": model.state_dict(), "val_loss": best_val}, "checkpoints/btt_v2_session_best.pt")
            print(
                f"step {step:3d}/{steps} | train_loss={m['loss_main']:.3f} | draft_ce={m['loss_draft_ce']:.3f}{val_str} | "
                f"peak_vram={peak_mb:.0f} MB | elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                flush=True,
            )

    train_time = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    weight_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    opt_mb = opt.state_memory_bytes() / (1024 ** 2)

    # Load best checkpoint for clean eval + generation
    best_ckpt = torch.load("checkpoints/btt_v2_session_best.pt", weights_only=True)
    model.load_state_dict(best_ckpt["model"])
    final_val = evaluate(model, val_data, batch_size=4, seq_len=seq_len, device=device)

    # Measure KV cache at T=1024 + greedy speculative speedup
    model.eval()
    p1024 = val_data[:1024].unsqueeze(0).to(device)
    with torch.no_grad():
        c1024 = model.create_cache()
        _ = model(p1024, cache=c1024)
    kv_kb = c1024.memory_bytes() / 1024.0
    del c1024

    p_bench = val_data[:128].unsqueeze(0).to(device)
    with torch.no_grad():
        _ = model.generate_standard(p_bench, max_new_tokens=16)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        _ = model.generate_standard(p_bench, max_new_tokens=128)
        torch.cuda.synchronize()
        std_tok_s = 128.0 / (time.perf_counter() - ts)

        _ = model.generate_speculative(p_bench, max_new_tokens=16, gamma=4)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        _, _, spec_stats = model.generate_speculative(p_bench, max_new_tokens=128, gamma=4)
        torch.cuda.synchronize()
        spec_tok_s = 128.0 / (time.perf_counter() - ts)

    # Generate live prompt responses!
    prompts = [
        "User: Can you check the GPU status and VRAM usage on the 4060 Ti?\n\nAssistant:",
        "User: Why was the loss spiking during training?\n\nAssistant:",
        "User: What should we benchmark next?\n\nAssistant:",
    ]
    samples = []
    print("\n" + "=" * 70 + "\nLIVE SAMPLE GENERATIONS (Best Val Checkpoint)\n" + "=" * 70, flush=True)
    for p in prompts:
        p_ids = torch.tensor([encode(p)], dtype=torch.long, device=device)
        gen_ids = sample_generate(model, p_ids, max_new_tokens=100, temp=0.7, top_p=0.9)
        gen_txt = decode(gen_ids)
        samples.append({"prompt": p, "completion": gen_txt})
        print(f"\n>>> {p}{gen_txt}\n", flush=True)

    summary = {
        "tokenizer": tok_name,
        "total_tokens": len(all_ids),
        "unique_params_m": round(n_params / 1e6, 2),
        "effective_layers": cfg.n_unique_layers * cfg.n_loops,
        "train_time_s": round(train_time, 1),
        "best_val_loss": round(final_val["val_loss"], 4),
        "best_val_ppl": round(final_val["val_ppl"], 2),
        "best_val_draft_loss": round(final_val["val_draft_loss"], 4),
        "peak_train_vram_mb": round(peak_mb, 1),
        "weight_vram_mb": round(weight_mb, 1),
        "opt_state_vram_mb": round(opt_mb, 1),
        "kv_cache_kb_at_1024": round(kv_kb, 1),
        "std_decode_tok_s": round(std_tok_s, 1),
        "spec_decode_tok_s": round(spec_tok_s, 1),
        "spec_speedup": round(spec_tok_s / max(1e-6, std_tok_s), 2),
        "spec_acceptance_pct": round(spec_stats["acceptance_rate"] * 100.0, 1),
        "samples": samples,
    }
    with open("runs/session_btt_v2_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "samples"}), flush=True)


if __name__ == "__main__":
    main()
