# Copyright (c) 2026 Talmeez Ahmad
"""
BTT v3 Experimental — Ghost-File Direct Tool-Calling Trainer & Live Execution Harness.

Trains BTT v2.1 (2x Compressed Attention + 16-tok Local Window + 2-to-1 Blended KV
+ Looped Core + Loop-1 Draft Head) with BTT-Adam (native BF16) on real Python
bug-fix & edit_file tool-calling tasks (zero toy stories!).

Then evaluates BTT v3 on 20 HELD-OUT UNSEEN ghost Python files:
  1. Writes each buggy ghost file to runs/ghost_sandbox/ghost_XX.py
  2. Confirms the unit test FAILS before BTT touches it
  3. BTT v3 generates a structured edit_file tool call
  4. Harness directly applies BTT v3's edit to the ghost file on disk
  5. Runs the real Python test assertions on the edited ghost file -> PASS/FAIL!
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


# ---------------------------------------------------------------------------
# 1. Diverse Real Python Bug-Fix + Tool-Calling Task Generator
# ---------------------------------------------------------------------------

def _make_tasks(seed: int, n_tasks: int, name_prefix: str):
    rng = random.Random(seed)
    tasks = []

    verbs = ["calc", "compute", "get", "eval", "run", "make", "find", "check", "build", "parse"]
    nouns = ["score", "total", "value", "delta", "limit", "ratio", "count", "index", "bound", "metric", "price", "rate", "span", "sum", "diff"]

    templates = [
        "tax_sign",
        "discount_sign",
        "max_vs_min",
        "inclusive_range",
        "even_filter",
        "odd_filter",
        "clamp_high",
        "reverse_str",
        "square_vs_double",
        "avg_empty",
    ]

    for i in range(n_tasks):
        tpl = templates[i % len(templates)]
        fn = f"{name_prefix}_{rng.choice(verbs)}_{rng.choice(nouns)}_{i}"
        k = rng.randint(2, 9)

        if tpl == "tax_sign":
            buggy = f"def {fn}(amount, rate):\n    return round(amount * (1 - rate), 2)\n"
            target = "    return round(amount * (1 - rate), 2)"
            replace = "    return round(amount * (1 + rate), 2)"
            err = f"AssertionError: {fn}(100, 0.2) == 80.0, expected 120.0"
            test_code = f"assert {fn}(100, 0.2) == 120.0 and {fn}(50, 0.1) == 55.0"

        elif tpl == "discount_sign":
            buggy = f"def {fn}(price, disc):\n    return round(price * (1 + disc), 2)\n"
            target = "    return round(price * (1 + disc), 2)"
            replace = "    return round(price * (1 - disc), 2)"
            err = f"AssertionError: {fn}(100, 0.25) == 125.0, expected 75.0"
            test_code = f"assert {fn}(100, 0.25) == 75.0 and {fn}(200, 0.1) == 180.0"

        elif tpl == "max_vs_min":
            buggy = f"def {fn}(nums):\n    return min(nums)\n"
            target = "    return min(nums)"
            replace = "    return max(nums)"
            err = f"AssertionError: {fn}([3, 9, 1]) == 1, expected 9"
            test_code = f"assert {fn}([3, 9, 1]) == 9 and {fn}([-5, -2, -8]) == -2"

        elif tpl == "inclusive_range":
            buggy = f"def {fn}(n):\n    return sum(range(1, n))\n"
            target = "    return sum(range(1, n))"
            replace = "    return sum(range(1, n + 1))"
            err = f"AssertionError: {fn}({k}) == {sum(range(1, k))}, expected {sum(range(1, k + 1))}"
            test_code = f"assert {fn}({k}) == {sum(range(1, k + 1))} and {fn}(5) == 15"

        elif tpl == "even_filter":
            buggy = f"def {fn}(items):\n    return [x for x in items if x % 2 == 1]\n"
            target = "    return [x for x in items if x % 2 == 1]"
            replace = "    return [x for x in items if x % 2 == 0]"
            err = f"AssertionError: {fn}([1, 2, 3, 4]) == [1, 3], expected [2, 4]"
            test_code = f"assert {fn}([1, 2, 3, 4, 6]) == [2, 4, 6]"

        elif tpl == "odd_filter":
            buggy = f"def {fn}(items):\n    return [x for x in items if x % 2 == 0]\n"
            target = "    return [x for x in items if x % 2 == 0]"
            replace = "    return [x for x in items if x % 2 == 1]"
            err = f"AssertionError: {fn}([1, 2, 3, 4]) == [2, 4], expected [1, 3]"
            test_code = f"assert {fn}([1, 2, 3, 4, 5]) == [1, 3, 5]"

        elif tpl == "clamp_high":
            buggy = f"def {fn}(val, hi):\n    return max(val, hi)\n"
            target = "    return max(val, hi)"
            replace = "    return min(val, hi)"
            err = f"AssertionError: {fn}(15, 10) == 15, expected 10"
            test_code = f"assert {fn}(15, 10) == 10 and {fn}(4, 10) == 4"

        elif tpl == "reverse_str":
            buggy = f"def {fn}(text):\n    return text[::1]\n"
            target = "    return text[::1]"
            replace = "    return text[::-1]"
            err = f"AssertionError: {fn}('abc') == 'abc', expected 'cba'"
            test_code = f"assert {fn}('abc') == 'cba' and {fn}('btt') == 'ttb'"

        elif tpl == "square_vs_double":
            buggy = f"def {fn}(x):\n    return x * 2\n"
            target = "    return x * 2"
            replace = "    return x * x"
            err = f"AssertionError: {fn}({k}) == {k * 2}, expected {k * k}"
            test_code = f"assert {fn}({k}) == {k * k} and {fn}(5) == 25"

        else:  # avg_empty
            buggy = f"def {fn}(vals):\n    return sum(vals) / len(vals)\n"
            target = "    return sum(vals) / len(vals)"
            replace = "    return sum(vals) / len(vals) if vals else 0.0"
            err = f"ZeroDivisionError: {fn}([]) raised ZeroDivisionError, expected 0.0"
            test_code = f"assert {fn}([]) == 0.0 and {fn}([2, 4]) == 3.0"

        fname = f"ghost_{i:03d}.py"
        prompt = (
            f"FILE: {fname}\n"
            f"```python\n{buggy}```\n"
            f"ERROR: {err}\n"
            f"TOOL_CALL: edit_file\n"
        )
        completion = (
            f"PATH: {fname}\n"
            f"TARGET: {target}\n"
            f"REPLACE: {replace}\n"
            f"END_CALL\n"
        )
        tasks.append({
            "fname": fname,
            "fn": fn,
            "template": tpl,
            "buggy": buggy,
            "target": target,
            "replace": replace,
            "err": err,
            "test_code": test_code,
            "prompt": prompt,
            "completion": completion,
            "full_text": prompt + completion + "\n",
        })
    return tasks


def build_tokenizer(text: str, vocab_size: int = 1024):
    os.makedirs("data", exist_ok=True)
    tmp_path = "data/v3_tool_corpus.txt"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(text)
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=["<unk>", "<eos>"])
    tok.train([tmp_path], trainer)
    tok.save("data/v3_tool_bpe.json")
    return (lambda s: tok.encode(s).ids), (lambda ids: tok.decode(ids)), tok.get_vocab_size()


def parse_tool_call(text: str):
    m_path = re.search(r"PATH:\s*(.+)", text)
    m_tgt = re.search(r"TARGET:\s*(.+)", text)
    m_rep = re.search(r"REPLACE:\s*(.+)", text)
    if not (m_path and m_tgt and m_rep):
        return None
    return {
        "path": m_path.group(1).strip(),
        "target": m_tgt.group(1).rstrip("\r\n"),
        "replace": m_rep.group(1).rstrip("\r\n"),
    }


def run_ghost_test(code: str, test_code: str) -> bool:
    ns = {}
    try:
        exec(code, ns, ns)
        exec(test_code, ns, ns)
        return True
    except Exception:
        return False


def main():
    os.makedirs("runs/ghost_sandbox", exist_ok=True)
    device = "cuda"

    # Train tasks use prefix "tr", held-out unseen test tasks use prefix "eval" (completely unseen identifiers!)
    train_tasks = _make_tasks(seed=42, n_tasks=1000, name_prefix="tr")
    test_tasks = _make_tasks(seed=9999, n_tasks=20, name_prefix="eval")

    corpus = "".join(t["full_text"] for t in train_tasks)
    encode, decode, vocab_size = build_tokenizer(corpus, vocab_size=1024)
    all_ids = torch.tensor(encode(corpus), dtype=torch.long)
    print(f"BTT v3 Tool-Calling Corpus: {len(train_tasks)} tasks | {len(all_ids):,} packed BPE tokens | vocab={vocab_size}", flush=True)

    # Compact, fast BTT v2.1 (~9.6M unique params, 18 eff layers, Native BF16 + BTT-Adam)
    cfg = BTTConfig(
        vocab_size=vocab_size,
        d_model=384,
        d_attn=192,
        n_heads=6,
        n_kv_heads=3,
        d_ff=1152,
        n_unique_layers=6,
        n_loops=3,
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
    opt = BTTAdam(model.parameters(), lr=8e-4, betas=(0.9, 0.95), weight_decay=0.05, cautious=True)
    print(f"BTT v3 Model: {model.count_parameters()/1e6:.2f}M unique params | 18 eff layers | BTT-Adam BF16", flush=True)

    # Sequence-packed training (zero padding waste!)
    steps = 300
    batch_size = 8
    seq_len = 512
    lr_max = 8e-4
    rng = torch.Generator()
    rng.manual_seed(2026)
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        if step <= 30:
            cur_lr = lr_max * (step / 30.0)
        else:
            prog = (step - 30) / max(1, steps - 30)
            cur_lr = lr_max * (0.05 + 0.475 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        max_s = len(all_ids) - seq_len - 1
        idx = torch.randint(0, max_s, (batch_size,), generator=rng)
        x = torch.stack([all_ids[i:i + seq_len] for i in idx]).to(device, non_blocking=True)
        y = torch.stack([all_ids[i + 1:i + 1 + seq_len] for i in idx]).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        _, loss, m = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 50 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            eta = (elapsed / step) * (steps - step)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            print(f"  step {step:3d}/{steps} | loss={m['loss_main']:.4f} | draft={m['loss_draft_ce']:.4f} | peak_vram={peak_mb:.0f} MB | elapsed={elapsed:.1f}s | eta={eta:.1f}s", flush=True)

    # -----------------------------------------------------------------------
    # LIVE GHOST-FILE TOOL-CALLING EXECUTION HARNESS (20 Unseen Files!)
    # -----------------------------------------------------------------------
    model.eval()
    print("\n" + "=" * 70)
    print("LIVE GHOST-FILE TOOL-CALLING TEST HARNESS (20 Unseen Buggy Files)")
    print("=" * 70, flush=True)

    format_ok = 0
    edit_applied = 0
    tests_passed = 0
    total_spec_accept = 0.0
    examples = []

    for idx_t, task in enumerate(test_tasks):
        ghost_path = os.path.join("runs/ghost_sandbox", task["fname"])
        with open(ghost_path, "w", encoding="utf-8") as f:
            f.write(task["buggy"])

        # Confirm buggy ghost file FAILS before BTT v3 edits it
        assert not run_ghost_test(task["buggy"], task["test_code"]), f"Ghost file {task['fname']} unexpectedly passed before edit!"

        # Run BTT v3 with self-speculative decoding to emit the edit_file tool call!
        p_ids = torch.tensor([encode(task["prompt"])], dtype=torch.long, device=device)
        out_ids, _, stats = model.generate_speculative(p_ids, max_new_tokens=64, gamma=5)
        total_spec_accept += stats["acceptance_rate"]
        gen_txt = decode(out_ids[0, p_ids.shape[1]:].tolist())
        if "END_CALL" in gen_txt:
            gen_txt = gen_txt.split("END_CALL")[0] + "END_CALL"

        call = parse_tool_call(gen_txt)
        passed = False
        if call is not None:
            format_ok += 1
            with open(ghost_path, "r", encoding="utf-8") as f:
                disk_code = f.read()
            if call["target"] in disk_code:
                edited_code = disk_code.replace(call["target"], call["replace"], 1)
                with open(ghost_path, "w", encoding="utf-8") as f:
                    f.write(edited_code)
                edit_applied += 1
                passed = run_ghost_test(edited_code, task["test_code"])
                if passed:
                    tests_passed += 1

        if idx_t < 3:
            examples.append({
                "file": task["fname"],
                "template": task["template"],
                "passed": passed,
                "buggy": task["buggy"].strip(),
                "tool_call": gen_txt.strip(),
            })

    avg_accept = 100.0 * total_spec_accept / len(test_tasks)
    print(f"  Unseen Ghost Files Tested : {len(test_tasks)}")
    print(f"  Valid Tool-Call Syntax    : {format_ok}/{len(test_tasks)} ({100*format_ok/len(test_tasks):.1f}%)")
    print(f"  Direct File Edit Applied  : {edit_applied}/{len(test_tasks)} ({100*edit_applied/len(test_tasks):.1f}%)")
    print(f"  Ghost Unit Tests PASSED   : {tests_passed}/{len(test_tasks)} ({100*tests_passed/len(test_tasks):.1f}%)")
    print(f"  Self-Speculative Accept   : {avg_accept:.1f}%")

    print("\n--- SAMPLE LIVE GHOST-FILE EDITS ---")
    for ex in examples:
        print(f"\n[{ex['file']} | {ex['template']} | PASS={ex['passed']}]")
        print(f"Before:\n{ex['buggy']}")
        print(f"BTT v3 Tool Call:\n{ex['tool_call']}")

    summary = {
        "train_time_s": round(time.perf_counter() - t0, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
        "format_ok": format_ok,
        "edit_applied": edit_applied,
        "tests_passed": tests_passed,
        "total_tests": len(test_tasks),
        "spec_acceptance_pct": round(avg_accept, 1),
    }
    with open("runs/v3_ghost_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nV3_SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
