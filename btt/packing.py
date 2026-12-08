# Copyright (c) 2026 Talmeez Ahmad
"""
Sequence Packing for BTT (Zero Padding Waste):
Packs variable-length documents (DeepSeek-R1 reasoning traces, tool-calling
trajectories, Python code, and general replay) end-to-end into exact fixed-length
blocks separated by <eos>, optionally tracking per-token loss masks so prompt
tokens can be ignored (-100) while 100% of every GPU step trains on real tokens.
"""

from typing import Callable, Iterable, List, Optional, Tuple
import torch


class PackedDataset:
    """
    Memory-efficient sequence-packed token dataset with optional target loss masks.
    Guarantees 0% padding waste across every training batch.
    """
    def __init__(self, input_ids: torch.Tensor, target_ids: torch.Tensor, seq_len: int):
        assert input_ids.shape == target_ids.shape
        n_blocks = len(input_ids) // seq_len
        assert n_blocks >= 1, f"Not enough tokens ({len(input_ids)}) for seq_len={seq_len}"
        total = n_blocks * seq_len
        self.x = input_ids[:total].view(n_blocks, seq_len).contiguous()
        self.y = target_ids[:total].view(n_blocks, seq_len).contiguous()
        self.seq_len = seq_len
        self.n_blocks = n_blocks
        self.total_tokens = total

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        encode_fn: Callable[[str], List[int]],
        eos_id: int,
        seq_len: int,
    ) -> "PackedDataset":
        """Pack raw documents end-to-end with <eos> separators (full LM loss on all tokens)."""
        buf: List[int] = []
        for t in texts:
            ids = encode_fn(t)
            if not ids:
                continue
            buf.extend(ids)
            buf.append(eos_id)
        flat = torch.tensor(buf, dtype=torch.long)
        return cls(flat[:-1], flat[1:], seq_len=seq_len)

    @classmethod
    def from_prompt_completion_pairs(
        cls,
        pairs: Iterable[Tuple[str, str]],
        encode_fn: Callable[[str], List[int]],
        eos_id: int,
        seq_len: int,
        mask_prompt: bool = False,
    ) -> "PackedDataset":
        """
        Pack (prompt, completion) pairs (e.g. R1 reasoning or edit_file tool calls)
        with zero padding waste. When mask_prompt=True, prompt target tokens are set
        to -100 so gradient updates focus 100% on reasoning & tool-call generation.
        """
        x_buf: List[int] = []
        y_buf: List[int] = []
        for prompt, completion in pairs:
            p_ids = encode_fn(prompt)
            c_ids = encode_fn(completion) + [eos_id]
            full = p_ids + c_ids
            if len(full) < 2:
                continue
            x_seq = full[:-1]
            y_seq = list(full[1:])
            if mask_prompt and len(p_ids) > 1:
                for i in range(len(p_ids) - 1):
                    y_seq[i] = -100
            x_buf.extend(x_seq)
            y_buf.extend(y_seq)
        return cls(
            torch.tensor(x_buf, dtype=torch.long),
            torch.tensor(y_buf, dtype=torch.long),
            seq_len=seq_len,
        )

    def sample_batch(self, batch_size: int, device: str, rng: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.n_blocks, (batch_size,), generator=rng)
        return (
            self.x[idx].to(device, non_blocking=True),
            self.y[idx].to(device, non_blocking=True),
        )
