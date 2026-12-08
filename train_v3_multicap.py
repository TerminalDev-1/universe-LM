# Copyright (c) 2026 Talmeez Ahmad
"""
BTT v3 Multi-Capability Distilled Checkpoint Trainer:
Distills BOTH:
  1. Open DeepSeek-R1 Reasoning Traces (bespokelabs/Bespoke-Stratos-17k, <think>...</think>)
  2. Real Python Ghost-File Direct Tool Calling (edit_file with exact PATH/TARGET/REPLACE)
  3. ~20% General Technical Replay Mixing (prevents single-task overfitting)

Uses:
  - Sequence Packing (btt/packing.py, zero padding waste)
  - BTT v2.1 Fast-Decode Architecture (~42M unique params, 18 eff. layers / ~126M eff. depth,
    2x Compressed Attention + 16-tok Local Window + 2-to-1 Blended KV + Loop-1 Draft Head)
  - BTT-Adam (native BF16, zero FP32 master weights, factored v, INT8 m, cautious updates)

Saves checkpoint: checkpoints/btt_v3_multicap_r1_tools.pt
Evaluates BOTH:
  - Live DeepSeek-R1 <think> reasoning trace generation
  - 20 Unseen Ghost-File Direct edit_file Execution + Unit Tests (including exact PATH match!)
"""

import json
import math
import os
import random
import re
import time
import torch
import torch.nn.functional as F

from btt.model import BTTConfig, BTTModel
from btt.optim import BTTAdam
from btt.packing import PackedDataset
from v3_ghost_harness import _make_tasks, parse_tool_call, run_ghost_test


def load_deepseek_r1_traces(max_examples: int = 1200, max_chars: int = 2400):
    """Download & parse open DeepSeek-R1 reasoning traces directly via huggingface_hub + pyarrow."""
    cache_json = "data/r1_stratos_traces.json"
    if os.path.exists(cache_json):
        with open(cache_json, "r", encoding="utf-8") as f:
            return json.load(f)

    os.makedirs("data", exist_ok=True)
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    api = HfApi()
    repo_id = "bespokelabs/Bespoke-Stratos-17k"
    files = [f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet")]
    assert files, f"No parquet files found in {repo_id}"
    pq_path = hf_hub_download(repo_id=repo_id, filename=files[0], repo_type="dataset")
    table = pq.read_table(pq_path)
    cols = table.column_names
    print(f"Loaded {repo_id} ({files[0]}): {len(table)} rows, cols={cols}", flush=True)

    traces = []
    # Bespoke-Stratos-17k uses 'conversations' list of {'from': 'user'/'assistant', 'value': ...}
    if "conversations" in cols:
        conv_col = table["conversations"].to_pylist()
        for conv in conv_col:
            if not isinstance(conv, list) or len(conv) < 2:
                continue
            u_txt = ""
            a_txt = ""
            for turn in conv:
                frm = (turn.get("from") or turn.get("role") or "").lower()
                val = (turn.get("value") or turn.get("content") or "").strip()
                if frm in ("user", "human") and not u_txt:
                    u_txt = val
                elif frm in ("assistant", "gpt") and not a_txt:
                    a_txt = val
            if not u_txt or not a_txt:
                continue
            # Normalize Bespoke-Stratos thought tags to standard <think>...</think>
            a_txt = a_txt.replace("<|begin_of_thought|>", "<think>\n").replace("<|end_of_thought|>", "\n</think>\n")
            a_txt = a_txt.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
            sample = f"USER: {u_txt[:500]}\nASSISTANT: {a_txt[:max_chars]}\n"
            if len(sample) >= 120:
                traces.append(sample)
            if len(traces) >= max_examples:
                break

    with open(cache_json, "w", encoding="utf-8") as f:
        json.dump(traces, f)
    print(f"Prepared {len(traces)} clean DeepSeek-R1 reasoning traces -> {cache_json}", flush=True)
    return traces


def build_multicap_tokenizer(texts, vocab_size: int = 8192):
    os.makedirs("data", exist_ok=True)
    corpus_path = "data/v3_multicap_corpus.txt"
    tok_path = "data/v3_multicap_bpe_8k.json"
    with open(corpus_path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(t)
            f.write("\n")

    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<unk>", "<eos>", "<think>", "</think>"],
    )
    tok.train([corpus_path], trainer)
    tok.save(tok_path)
    eos_id = tok.token_to_id("<eos>")
    return (lambda s: tok.encode(s).ids), (lambda ids: tok.decode(ids)), tok.get_vocab_size(), eos_id


@torch.no_grad()
def sample_generate(model: BTTModel, prompt_ids: torch.Tensor, eos_id: int, max_new_tokens: int = 160, temp: float = 0.6, top_p: float = 0.92, rep_penalty: float = 1.06):
    model.eval()
    cache = model.create_cache()
    logits = model(prompt_ids, cache=cache, n_loops=model.cfg.n_loops, commit_cache=True)
    generated = prompt_ids[0].tolist()

    for _ in range(max_new_tokens):
        next_logits = logits[0, -1, :].float()
        for tid in set(generated[-64:]):
            if next_logits[tid] > 0:
                next_logits[tid] /= rep_penalty
            else:
                next_logits[tid] *= rep_penalty
        next_logits = next_logits / max(1e-5, temp)
        probs = F.softmax(next_logits, dim=-1)
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        sp[cum - sp > top_p] = 0.0
        sp = sp / sp.sum().clamp(min=1e-12)
        pick = torch.multinomial(sp, 1)
        tok_id = si[pick].item()
        if tok_id == eos_id:
            break
        generated.append(tok_id)
        logits = model(torch.tensor([[tok_id]], device=prompt_ids.device), cache=cache, n_loops=model.cfg.n_loops, commit_cache=True)
    return generated[prompt_ids.shape[1]:]


def main():
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("runs/ghost_sandbox_v3", exist_ok=True)
    device = "cuda"

    # 1. Load DeepSeek-R1 Reasoning Traces
    r1_traces = load_deepseek_r1_traces(max_examples=1200, max_chars=2000)

    # 2. Generate Python Ghost-File Tool-Calling Tasks (1,200 train + 20 unseen eval)
    tool_train = _make_tasks(seed=42, n_tasks=1200, name_prefix="tr")
    tool_test = _make_tasks(seed=9999, n_tasks=20, name_prefix="eval")
    tool_texts = [t["full_text"] for t in tool_train]

    # 3. General Technical Replay (~20% mix from clean session text if present)
    replay_texts = []
    if os.path.exists("data/session_clean.txt"):
        with open("data/session_clean.txt", "r", encoding="utf-8") as f:
            chunks = f.read().split("\n\nUser: ")
            for c in chunks[:350]:
                c = c.strip()
                if len(c) > 40:
                    replay_texts.append(("User: " + c)[:1200] + "\n")

    # Mix & shuffle: ~45% DeepSeek-R1 reasoning + ~40% Tool-Calling + ~15% Replay
    rng_py = random.Random(2026)
    all_docs = r1_traces + (tool_texts * 2) + replay_texts
    rng_py.shuffle(all_docs)

    encode, decode, vocab_size, eos_id = build_multicap_tokenizer(all_docs, vocab_size=8192)
    packed = PackedDataset.from_texts(all_docs, encode, eos_id=eos_id, seq_len=512)
    print(
        f"Multi-Cap Sequence-Packed Dataset: {len(r1_traces)} R1 traces + {len(tool_train)} tool tasks + {len(replay_texts)} replay chunks\n"
        f"  -> {packed.n_blocks:,} packed blocks x 512 = {packed.total_tokens:,} tokens (0% padding waste!) | vocab={vocab_size}",
        flush=True,
    )

    # ~40M unique params = ~120M effective depth (18 eff layers) in native BF16 + BTT-Adam!
    cfg = BTTConfig(
        vocab_size=vocab_size,
        d_model=640,
        d_attn=320,          # 2x Compressed Attention with full RoPE positions!
        n_heads=10,          # head_dim = 32
        n_kv_heads=5,
        d_ff=1792,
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
    opt = BTTAdam(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.08, cautious=True)
    n_params = model.count_parameters()
    print(f"BTT v3 Multi-Cap | Unique params: {n_params/1e6:.2f}M (eff ~{3*n_params/1e6:.1f}M) | 18 eff layers | BTT-Adam BF16", flush=True)

    steps = 500
    batch_size = 8
    lr_max = 6e-4
    rng = torch.Generator()
    rng.manual_seed(2026)
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        if step <= 40:
            cur_lr = lr_max * (step / 40.0)
        else:
            prog = (step - 40) / max(1, steps - 40)
            cur_lr = lr_max * (0.08 + 0.46 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x, y = packed.sample_batch(batch_size, device, rng)
        opt.zero_grad(set_to_none=True)
        _, loss, m = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 50 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            eta = (elapsed / step) * (steps - step)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            toks_seen = step * batch_size * 512
            print(
                f"  step {step:3d}/{steps} | loss={m['loss_main']:.3f} | draft={m['loss_draft_ce']:.3f} | "
                f"toks={toks_seen/1e6:.2f}M | peak_vram={peak_mb:.0f} MB | elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                flush=True,
            )

    train_time = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    weight_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    opt_mb = opt.state_memory_bytes() / (1024 ** 2)

    ckpt_path = "checkpoints/btt_v3_multicap_r1_tools.pt"
    torch.save({"cfg": cfg.__dict__, "model": model.state_dict(), "vocab_size": vocab_size, "eos_id": eos_id}, ckpt_path)
    print(f"\nSaved multi-capability checkpoint -> {ckpt_path}", flush=True)

    # -----------------------------------------------------------------------
    # QA 1: Live DeepSeek-R1 Reasoning Trace Generation
    # -----------------------------------------------------------------------
    model.eval()
    r1_prompts = [
        "USER: What is 15 * 12 + 8? Show your reasoning step by step.\nASSISTANT: <think>\n",
        "USER: Write a Python function to check if a string is a palindrome.\nASSISTANT: <think>\n",
    ]
    print("\n" + "=" * 70 + "\nQA 1: LIVE DEEPSEEK-R1 REASONING TRACE GENERATION\n" + "=" * 70, flush=True)
    r1_outputs = []
    for p in r1_prompts:
        p_ids = torch.tensor([encode(p)], dtype=torch.long, device=device)
        gen = decode(sample_generate(model, p_ids, eos_id=eos_id, max_new_tokens=140))
        r1_outputs.append({"prompt": p, "output": gen})
        print(f"\n>>> {p}{gen}\n", flush=True)

    # -----------------------------------------------------------------------
    # QA 2: Live 20 Unseen Ghost-File Direct edit_file Tool-Calling Harness
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70 + "\nQA 2: LIVE 20 UNSEEN GHOST-FILE TOOL-CALLING HARNESS\n" + "=" * 70, flush=True)
    format_ok = 0
    path_exact = 0
    edit_applied = 0
    tests_passed = 0
    total_accept = 0.0

    for task in tool_test:
        ghost_path = os.path.join("runs/ghost_sandbox_v3", task["fname"])
        with open(ghost_path, "w", encoding="utf-8") as f:
            f.write(task["buggy"])
        assert not run_ghost_test(task["buggy"], task["test_code"])

        p_ids = torch.tensor([encode(task["prompt"])], dtype=torch.long, device=device)
        out_ids, _, stats = model.generate_speculative(p_ids, max_new_tokens=64, gamma=5)
        total_accept += stats["acceptance_rate"]
        gen_txt = decode(out_ids[0, p_ids.shape[1]:].tolist())
        if "END_CALL" in gen_txt:
            gen_txt = gen_txt.split("END_CALL")[0] + "END_CALL"

        call = parse_tool_call(gen_txt)
        if call is not None:
            format_ok += 1
            if call["path"] == task["fname"]:
                path_exact += 1
            with open(ghost_path, "r", encoding="utf-8") as f:
                disk_code = f.read()
            if call["target"] in disk_code:
                edited = disk_code.replace(call["target"], call["replace"], 1)
                with open(ghost_path, "w", encoding="utf-8") as f:
                    f.write(edited)
                edit_applied += 1
                if run_ghost_test(edited, task["test_code"]):
                    tests_passed += 1

    avg_accept = 100.0 * total_accept / len(tool_test)
    summary = {
        "unique_params_m": round(n_params / 1e6, 2),
        "effective_params_m": round(3 * n_params / 1e6, 1),
        "train_time_s": round(train_time, 1),
        "tokens_seen_m": round((steps * batch_size * 512) / 1e6, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "weight_vram_mb": round(weight_mb, 1),
        "opt_state_vram_mb": round(opt_mb, 1),
        "tool_format_ok": format_ok,
        "tool_path_exact": path_exact,
        "tool_edit_applied": edit_applied,
        "tool_tests_passed": tests_passed,
        "tool_total": len(tool_test),
        "spec_acceptance_pct": round(avg_accept, 1),
        "checkpoint": ckpt_path,
    }
    with open("runs/v3_multicap_results.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "r1_outputs": r1_outputs}, f, indent=2)
    print(f"  Valid Tool Syntax : {format_ok}/20 | Exact PATH Match: {path_exact}/20 | Edits Applied: {edit_applied}/20 | Unit Tests PASSED: {tests_passed}/20 | Spec Accept: {avg_accept:.1f}%")
    print("MULTICAP_SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
