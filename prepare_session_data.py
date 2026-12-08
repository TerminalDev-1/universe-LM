# Copyright (c) 2026 Talmeez Ahmad
"""
Extracts clean, natural User/Assistant conversation text from a Claude session JSONL
(stripping all JSON wrappers, metadata, tool_use/tool_result dumps, and duplicates).
"""

import json
import os
import re


def extract_text_from_message(msg) -> str:
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "text":
                txt = (blk.get("text") or "").strip()
                if txt:
                    parts.append(txt)
        return "\n\n".join(parts).strip()
    return ""


def clean_text(txt: str) -> str:
    # Strip system-reminder / XML hook wrappers if present
    txt = re.sub(r"<system-reminder>.*?</system-reminder>", "", txt, flags=re.DOTALL)
    txt = re.sub(r"<command-message>.*?</command-message>", "", txt, flags=re.DOTALL)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def main():
    src = r"C:\Users\gamer\Desktop\AI projects\cosmic\claude-session-latest\transcript.jsonl"
    os.makedirs("data", exist_ok=True)
    out_path = "data/session_clean.txt"

    turns = []
    seen_hashes = set()
    n_user = 0
    n_asst = 0

    with open(src, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            t = obj.get("type")
            if t not in ("user", "assistant"):
                continue
            if obj.get("isSidechain"):
                continue
            raw_txt = extract_text_from_message(obj.get("message"))
            txt = clean_text(raw_txt)
            if not txt or len(txt) < 4:
                continue
            # Skip raw JSON dumps or giant terminal pastes (>8000 chars)
            if txt.startswith("{") and txt.endswith("}"):
                continue
            if len(txt) > 8000:
                txt = txt[:8000] + "\n..."

            key = (t, txt[:200], len(txt))
            if key in seen_hashes:
                continue
            seen_hashes.add(key)

            role = "User" if t == "user" else "Assistant"
            if t == "user":
                n_user += 1
            else:
                n_asst += 1
            turns.append(f"{role}: {txt}")

    full_text = "\n\n".join(turns) + "\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    print(f"Extracted {len(turns):,} clean turns ({n_user:,} User, {n_asst:,} Assistant)")
    print(f"Total size: {len(full_text):,} chars ({len(full_text)/1e6:.2f} MB) -> {out_path}")
    print("\n--- SAMPLE PREVIEW (first 600 chars) ---")
    print(full_text[:600])
    print("--- END PREVIEW ---")


if __name__ == "__main__":
    main()
