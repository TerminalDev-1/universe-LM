# Copyright (c) 2026 Talmeez Ahmad
"""
Universe-LM v4 (Internal Codename: BTT v4) — 100% GPU-Resident Low-VRAM Architecture:
1. 2x Compressed Attention Layers (d_attn = d_model // 2) with Full RoPE Positions
   + Fused QKV (wqkv) and Fused SwiGLU (w13).
2. Hybrid Crisp Local Window (W=16) + 2-to-1 Blended Long-Range KV (T x T/2).
3. Option B — Anti-Contamination 2-Chunk KV Cache (Base KV + Deep KV):
   - Chunk 1 (Base KV): Written ONCE on Loop 0, strictly READ-ONLY afterward.
     Loop 0 & the Loop-1 Draft Head NEVER see overwritten Loop-2/3 states ->
     zero KV contamination & exact train-vs-decode parity!
   - Chunk 2 (Deep KV): Written/refined ONLY by Loops 1..K-1, combined cleanly
     with Base KV via a learned per-head gate (zero extra attention length!).
4. 128-Token Chunked LM-Head Cross-Entropy + Draft Auxiliary Loss (CE + KL):
   Eliminates giant (B, T, V) logit VRAM spikes during training.
5. Optional 100% GPU-Resident INT8 Linear Weights (use_int8_weights=True):
   Cuts weight VRAM 2x (1 B/param) with zero PCIe offloading for 2B+ unique /
   6B+ effective models on an 8 GB GPU.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .quant import Int8Linear


REASONING_EFFORT_LOOPS = {
    "low": 1,     # Fast Loop-1 Draft Head path (1x depth)
    "medium": 2,  # Balanced reasoning (2x effective depth)
    "high": 3,    # Deep reasoning (3x effective depth)
    "max": 4,     # Maximum test-time compute (4x effective depth)
}


@dataclass
class BTTConfig:
    vocab_size: int = 50257
    d_model: int = 384
    d_attn: int = 192          # 2x compressed attention width (d_model // 2)
    n_heads: int = 6           # head_dim = d_attn // n_heads = 32
    n_kv_heads: int = 3
    d_ff: int = 1152           # Reinvest saved attention params into SwiGLU MLP
    n_unique_layers: int = 6
    n_loops: int = 4           # Supports low=1, medium=2, high=3, max=4 natively!
    local_window: int = 16
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    draft_ce_weight: float = 0.10
    draft_kl_weight: float = 0.08
    draft_kl_temp: float = 1.5
    grad_checkpoint: bool = True
    lm_head_chunk_size: int = 128
    use_int8_weights: bool = False
    tie_embeddings: bool = True


def _make_linear(in_f: int, out_f: int, bias: bool = False, use_int8: bool = False, grad_bits: int = 4) -> nn.Module:
    if use_int8:
        return Int8Linear(in_f, out_f, bias=bias, grad_bits=grad_bits)
    return nn.Linear(in_f, out_f, bias=bias)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(orig_dtype)


def build_rope_cache(max_seq_len: int, head_dim: int, theta: float = 10000.0, device=None):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    c = cos.to(x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin.to(x.dtype).unsqueeze(0).unsqueeze(0)
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


class KVChunk:
    """One static pre-allocated KV chunk (either Base KV or Deep KV)."""
    def __init__(self, max_seq_len: int = 2048, local_window: int = 16):
        self.max_pairs = (max_seq_len // 2) + 2
        self.tail_cap = local_window + 32
        self.k_global: Optional[torch.Tensor] = None  # (B, H_kv, 1 + max_pairs, d_h); slot 0 = sink
        self.v_global: Optional[torch.Tensor] = None
        self.k_tail: Optional[torch.Tensor] = None    # (B, H_kv, tail_cap, d_h)
        self.v_tail: Optional[torch.Tensor] = None
        self.n_pairs: int = 0
        self.tail_len: int = 0
        self.seq_len: int = 0

    def ensure_allocated(self, B: int, H_kv: int, head_dim: int, device, dtype, k_sink: torch.Tensor, v_sink: torch.Tensor):
        if self.k_global is None:
            self.k_global = torch.empty((B, H_kv, 1 + self.max_pairs, head_dim), device=device, dtype=dtype)
            self.v_global = torch.empty((B, H_kv, 1 + self.max_pairs, head_dim), device=device, dtype=dtype)
            self.k_global[:, :, 0:1, :] = k_sink.to(dtype)
            self.v_global[:, :, 0:1, :] = v_sink.to(dtype)
            self.k_tail = torch.empty((B, H_kv, self.tail_cap, head_dim), device=device, dtype=dtype)
            self.v_tail = torch.empty((B, H_kv, self.tail_cap, head_dim), device=device, dtype=dtype)

    def snapshot(self):
        kt = None if self.k_tail is None or self.tail_len == 0 else self.k_tail[:, :, :self.tail_len, :].clone()
        vt = None if self.v_tail is None or self.tail_len == 0 else self.v_tail[:, :, :self.tail_len, :].clone()
        return (self.n_pairs, self.tail_len, self.seq_len, kt, vt)

    def restore(self, snap):
        self.n_pairs, self.tail_len, self.seq_len, kt, vt = snap
        if kt is not None and self.tail_len > 0:
            self.k_tail[:, :, :self.tail_len, :].copy_(kt)
            self.v_tail[:, :, :self.tail_len, :].copy_(vt)

    def memory_bytes(self) -> int:
        if self.k_global is None:
            return 0
        B, H_kv, _, D = self.k_global.shape
        elem = self.k_global.element_size()
        active_slots = self.n_pairs + self.tail_len
        return 2 * B * H_kv * active_slots * D * elem


class LayerKVCache:
    """
    Option B Anti-Contamination 2-Chunk KV Cache for ONE unique layer:
      - base: Written ONCE on Loop 0, strictly READ-ONLY for Loops 1..K-1.
      - deep: Written/refined ONLY on Loops 1..K-1 (never overwrites base!).
    """
    def __init__(self, max_seq_len: int = 2048, local_window: int = 16):
        self.base = KVChunk(max_seq_len=max_seq_len, local_window=local_window)
        self.deep = KVChunk(max_seq_len=max_seq_len, local_window=local_window)

    @property
    def seq_len(self) -> int:
        return self.base.seq_len

    def snapshot(self):
        return (self.base.snapshot(), self.deep.snapshot())

    def restore(self, snap):
        self.base.restore(snap[0])
        self.deep.restore(snap[1])

    def memory_bytes(self) -> int:
        return self.base.memory_bytes() + self.deep.memory_bytes()


class SharedKVCache:
    """One 2-chunk LayerKVCache per unique layer — zero contamination across loops."""
    def __init__(self, n_unique_layers: int, max_seq_len: int = 2048, local_window: int = 16):
        self.layers = [LayerKVCache(max_seq_len=max_seq_len, local_window=local_window) for _ in range(n_unique_layers)]

    @property
    def seq_len(self) -> int:
        return self.layers[0].seq_len if self.layers else 0

    def snapshot(self):
        return [layer.snapshot() for layer in self.layers]

    def restore(self, snap):
        for layer, st in zip(self.layers, snap):
            layer.restore(st)

    def memory_bytes(self) -> int:
        return sum(layer.memory_bytes() for layer in self.layers)


class CompressedBlendedAttention(nn.Module):
    """
    Universe-LM v4 Compressed Blended Attention with Option B 2-Chunk KV Cache:
    - 2x Compressed Attention Layer (d_attn = d_model // 2) with full RoPE positions.
    - Crisp Local Window (W=16) + 2-to-1 Blended Long-Range Memory.
    - Anti-Contamination 2-Chunk KV:
        * loop_idx == 0: writes & reads ONLY Base KV (immutable afterward!).
        * loop_idx >  0: writes & refines Deep KV, attends to gated blend
          (1 - g) * Base + g * Deep (zero contamination of Base KV!).
    """
    def __init__(self, cfg: BTTConfig):
        super().__init__()
        assert cfg.d_attn % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        assert cfg.local_window % 2 == 0 and cfg.local_window >= 2
        self.d_model = cfg.d_model
        self.d_attn = cfg.d_attn
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_attn // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.local_window = cfg.local_window

        self.q_size = cfg.n_heads * self.head_dim
        self.kv_size = cfg.n_kv_heads * self.head_dim
        self.wqkv = _make_linear(cfg.d_model, self.q_size + 2 * self.kv_size, bias=False, use_int8=cfg.use_int8_weights)
        self.wo = _make_linear(self.q_size, cfg.d_model, bias=False, use_int8=cfg.use_int8_weights)

        # Learned gated 2-to-1 pair blender (small -> kept BF16/FP32)
        self.k_blend_gate = nn.Linear(2 * self.head_dim, self.head_dim, bias=True)
        self.v_blend_gate = nn.Linear(2 * self.head_dim, self.head_dim, bias=True)
        nn.init.zeros_(self.k_blend_gate.bias)
        nn.init.zeros_(self.v_blend_gate.bias)

        # Learned attention sink slot
        self.k_sink = nn.Parameter(torch.randn(1, cfg.n_kv_heads, 1, self.head_dim) * 0.02)
        self.v_sink = nn.Parameter(torch.zeros(1, cfg.n_kv_heads, 1, self.head_dim))

        # Deep KV refinement gate across Loops 1..K-1 (operates ONLY on Deep KV chunk)
        self.kv_refine_gate = nn.Parameter(torch.full((1, cfg.n_kv_heads, 1, self.head_dim), -1.0))

        # Gate blending read-only Base KV with writable Deep KV during Loops 1..K-1
        self.deep_kv_gate = nn.Parameter(torch.zeros(1, cfg.n_kv_heads, 1, self.head_dim))

        # Per-head merge gate between crisp local window & global blended memory
        self.local_gate = nn.Parameter(torch.zeros(1, cfg.n_heads, 1, 1))

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        B, H_kv, S, D = x.shape
        return x.unsqueeze(2).expand(B, H_kv, self.n_rep, S, D).reshape(B, H_kv * self.n_rep, S, D)

    def _blend_pairs(self, k_even: torch.Tensor, k_odd: torch.Tensor,
                     v_even: torch.Tensor, v_odd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gk = torch.sigmoid(self.k_blend_gate(torch.cat([k_even, k_odd], dim=-1)))
        gv = torch.sigmoid(self.v_blend_gate(torch.cat([v_even, v_odd], dim=-1)))
        return gk * k_even + (1.0 - gk) * k_odd, gv * v_even + (1.0 - gv) * v_odd

    def _build_global_mask(self, q_positions: torch.Tensor, num_pairs: int, device: torch.device) -> torch.Tensor:
        W = self.local_window
        T = q_positions.shape[0]
        mask = torch.zeros((T, num_pairs + 1), dtype=torch.bool, device=device)
        mask[:, 0] = True
        if num_pairs > 0:
            pair_end = (2 * torch.arange(num_pairs, device=device) + 1).unsqueeze(0)
            cutoff = (q_positions - W).unsqueeze(1)
            mask[:, 1:] = pair_end <= cutoff
        return mask

    def _forward_decode_single(
        self,
        q: torch.Tensor,
        k_tok: torch.Tensor,
        v_tok: torch.Tensor,
        start_pos: int,
        loop_idx: int,
        base_kv_mem: Optional[List[Optional[torch.Tensor]]],
        loop_deep_kv: Optional[List[Optional[torch.Tensor]]],
        layer_cache: LayerKVCache,
        commit_base: bool,
        commit_deep: bool,
    ) -> torch.Tensor:
        """Zero-allocation T=1 decode path with Option B 2-Chunk Anti-Contamination KV."""
        B = q.shape[0]
        W = self.local_window
        base_c = layer_cache.base
        deep_c = layer_cache.deep
        base_c.ensure_allocated(B, self.n_kv_heads, self.head_dim, q.device, q.dtype, self.k_sink, self.v_sink)
        deep_c.ensure_allocated(B, self.n_kv_heads, self.head_dim, q.device, q.dtype, self.k_sink, self.v_sink)

        if loop_idx == 0:
            # LOOP 0: Reads & writes ONLY Base KV chunk (100% uncontaminated!)
            tl = base_c.tail_len
            base_c.k_tail[:, :, tl:tl + 1, :] = k_tok
            base_c.v_tail[:, :, tl:tl + 1, :] = v_tok
            S = tl + 1
            n_new_pairs = 1 if S >= W + 2 else 0
            if n_new_pairs == 1:
                new_kb, new_vb = self._blend_pairs(
                    base_c.k_tail[:, :, 0:1, :], base_c.k_tail[:, :, 1:2, :],
                    base_c.v_tail[:, :, 0:1, :], base_c.v_tail[:, :, 1:2, :],
                )
                p_slot = 1 + base_c.n_pairs
                base_c.k_global[:, :, p_slot:p_slot + 1, :] = new_kb
                base_c.v_global[:, :, p_slot:p_slot + 1, :] = new_vb

            g_len = 1 + base_c.n_pairs + n_new_pairs
            k_g_base = base_c.k_global[:, :, :g_len, :]
            v_g_base = base_c.v_global[:, :, :g_len, :]
            out_global = F.scaled_dot_product_attention(q, self._repeat_kv(k_g_base), self._repeat_kv(v_g_base), is_causal=False)

            l_start = 0 if S <= W + 1 else (S - (W + 1))
            k_l_base = base_c.k_tail[:, :, l_start:S, :].clone() if (commit_base and n_new_pairs == 1) else base_c.k_tail[:, :, l_start:S, :]
            v_l_base = base_c.v_tail[:, :, l_start:S, :].clone() if (commit_base and n_new_pairs == 1) else base_c.v_tail[:, :, l_start:S, :]
            out_local = F.scaled_dot_product_attention(q, self._repeat_kv(k_l_base), self._repeat_kv(v_l_base), is_causal=False)

            if base_kv_mem is not None:
                base_kv_mem[0] = k_g_base
                base_kv_mem[1] = v_g_base
                base_kv_mem[2] = k_l_base
                base_kv_mem[3] = v_l_base

            if commit_base:
                if n_new_pairs == 1:
                    base_c.n_pairs += 1
                    rem = S - 2
                    base_c.k_tail[:, :, :rem, :].copy_(base_c.k_tail[:, :, 2:S, :].clone())
                    base_c.v_tail[:, :, :rem, :].copy_(base_c.v_tail[:, :, 2:S, :].clone())
                    base_c.tail_len = rem
                else:
                    base_c.tail_len = S
                base_c.seq_len = start_pos + 1
        else:
            # LOOPS 1..K-1: Writes ONLY to Deep KV chunk, reads gated blend of Base (read-only) + Deep!
            tl = deep_c.tail_len
            deep_c.k_tail[:, :, tl:tl + 1, :] = k_tok
            deep_c.v_tail[:, :, tl:tl + 1, :] = v_tok
            S = tl + 1
            n_new_pairs = 1 if S >= W + 2 else 0
            if n_new_pairs == 1:
                new_kb, new_vb = self._blend_pairs(
                    deep_c.k_tail[:, :, 0:1, :], deep_c.k_tail[:, :, 1:2, :],
                    deep_c.v_tail[:, :, 0:1, :], deep_c.v_tail[:, :, 1:2, :],
                )
                if loop_deep_kv is not None:
                    if loop_deep_kv[0] is None:
                        loop_deep_kv[0] = new_kb
                        loop_deep_kv[1] = new_vb
                    else:
                        alpha = torch.sigmoid(self.kv_refine_gate).to(new_kb.dtype)
                        new_kb = loop_deep_kv[0] + alpha * (new_kb - loop_deep_kv[0])
                        new_vb = loop_deep_kv[1] + alpha * (new_vb - loop_deep_kv[1])
                        loop_deep_kv[0] = new_kb
                        loop_deep_kv[1] = new_vb
                p_slot = 1 + deep_c.n_pairs
                deep_c.k_global[:, :, p_slot:p_slot + 1, :] = new_kb
                deep_c.v_global[:, :, p_slot:p_slot + 1, :] = new_vb

            g_len = 1 + deep_c.n_pairs + n_new_pairs
            gd = torch.sigmoid(self.deep_kv_gate).to(q.dtype)
            k_g_mix = (1.0 - gd) * base_kv_mem[0] + gd * deep_c.k_global[:, :, :g_len, :]
            v_g_mix = (1.0 - gd) * base_kv_mem[1] + gd * deep_c.v_global[:, :, :g_len, :]
            out_global = F.scaled_dot_product_attention(q, self._repeat_kv(k_g_mix), self._repeat_kv(v_g_mix), is_causal=False)

            l_start = 0 if S <= W + 1 else (S - (W + 1))
            k_l_mix = (1.0 - gd) * base_kv_mem[2] + gd * deep_c.k_tail[:, :, l_start:S, :]
            v_l_mix = (1.0 - gd) * base_kv_mem[3] + gd * deep_c.v_tail[:, :, l_start:S, :]
            out_local = F.scaled_dot_product_attention(q, self._repeat_kv(k_l_mix), self._repeat_kv(v_l_mix), is_causal=False)

            if commit_deep:
                if n_new_pairs == 1:
                    deep_c.n_pairs += 1
                    rem = S - 2
                    deep_c.k_tail[:, :, :rem, :].copy_(deep_c.k_tail[:, :, 2:S, :].clone())
                    deep_c.v_tail[:, :, :rem, :].copy_(deep_c.v_tail[:, :, 2:S, :].clone())
                    deep_c.tail_len = rem
                else:
                    deep_c.tail_len = S
                deep_c.seq_len = start_pos + 1

        lg = torch.sigmoid(self.local_gate).to(q.dtype)
        out = (1.0 - lg) * out_global + lg * out_local
        out = out.transpose(1, 2).contiguous().view(B, 1, self.d_attn)
        return self.wo(out)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        start_pos: int = 0,
        loop_idx: int = 0,
        base_kv_mem: Optional[List[Optional[torch.Tensor]]] = None,
        deep_kv_mem: Optional[List[Optional[torch.Tensor]]] = None,
        layer_cache: Optional[LayerKVCache] = None,
        commit_base: bool = False,
        commit_deep: bool = False,
    ) -> torch.Tensor:
        """
        base_kv_mem: [k_global_base, v_global_base, k_stream_base, v_stream_base] (written on loop 0, read-only on loop > 0)
        deep_kv_mem: [new_kb_deep, new_vb_deep] (refined across loops 1..K-1)
        """
        B, T, _ = x.shape
        qkv = self.wqkv(x)
        q, k_tok, v_tok = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k_tok = k_tok.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_tok = v_tok.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k_tok = apply_rope(k_tok, cos, sin)

        if T == 1 and layer_cache is not None:
            return self._forward_decode_single(
                q, k_tok, v_tok, start_pos, loop_idx, base_kv_mem, deep_kv_mem, layer_cache, commit_base, commit_deep
            )

        W = self.local_window
        device = x.device

        # Choose active chunk (base for loop 0, deep for loops 1..K-1)
        active_chunk = None
        if layer_cache is not None:
            layer_cache.base.ensure_allocated(B, self.n_kv_heads, self.head_dim, device, q.dtype, self.k_sink, self.v_sink)
            layer_cache.deep.ensure_allocated(B, self.n_kv_heads, self.head_dim, device, q.dtype, self.k_sink, self.v_sink)
            active_chunk = layer_cache.base if loop_idx == 0 else layer_cache.deep
            tail_len_before = active_chunk.tail_len
            if tail_len_before > 0:
                k_stream = torch.cat([active_chunk.k_tail[:, :, :tail_len_before, :], k_tok], dim=2)
                v_stream = torch.cat([active_chunk.v_tail[:, :, :tail_len_before, :], v_tok], dim=2)
            else:
                k_stream, v_stream = k_tok, v_tok
        else:
            k_stream, v_stream = k_tok, v_tok
            tail_len_before = 0

        S = k_stream.shape[2]
        n_new_pairs = max(0, (S - W) // 2)

        if n_new_pairs > 0:
            new_kb, new_vb = self._blend_pairs(
                k_stream[:, :, 0:2 * n_new_pairs:2, :],
                k_stream[:, :, 1:2 * n_new_pairs:2, :],
                v_stream[:, :, 0:2 * n_new_pairs:2, :],
                v_stream[:, :, 1:2 * n_new_pairs:2, :],
            )
            if loop_idx > 0 and deep_kv_mem is not None:
                if deep_kv_mem[0] is None:
                    deep_kv_mem[0] = new_kb
                    deep_kv_mem[1] = new_vb
                else:
                    alpha = torch.sigmoid(self.kv_refine_gate).to(new_kb.dtype)
                    new_kb = deep_kv_mem[0] + alpha * (new_kb - deep_kv_mem[0])
                    new_vb = deep_kv_mem[1] + alpha * (new_vb - deep_kv_mem[1])
                    deep_kv_mem[0] = new_kb
                    deep_kv_mem[1] = new_vb
        else:
            new_kb, new_vb = None, None

        # Assemble this chunk's global blended KV
        if active_chunk is not None:
            p0 = 1 + active_chunk.n_pairs
            if new_kb is not None:
                active_chunk.k_global[:, :, p0:p0 + n_new_pairs, :] = new_kb
                active_chunk.v_global[:, :, p0:p0 + n_new_pairs, :] = new_vb
            g_len = p0 + n_new_pairs
            k_global_cur = active_chunk.k_global[:, :, :g_len, :]
            v_global_cur = active_chunk.v_global[:, :, :g_len, :]
        else:
            parts_k = [self.k_sink.to(q.dtype).expand(B, -1, -1, -1)]
            parts_v = [self.v_sink.to(q.dtype).expand(B, -1, -1, -1)]
            if new_kb is not None:
                parts_k.append(new_kb)
                parts_v.append(new_vb)
            k_global_cur = torch.cat(parts_k, dim=2)
            v_global_cur = torch.cat(parts_v, dim=2)

        # Option B: On Loop 0, store Base KV as immutable anchor; on Loop > 0, blend Base (read-only) + Deep!
        if loop_idx == 0:
            if base_kv_mem is not None:
                base_kv_mem[0] = k_global_cur
                base_kv_mem[1] = v_global_cur
                base_kv_mem[2] = k_stream
                base_kv_mem[3] = v_stream
            k_global_eff, v_global_eff = k_global_cur, v_global_cur
            k_stream_eff, v_stream_eff = k_stream, v_stream
        else:
            gd = torch.sigmoid(self.deep_kv_gate).to(q.dtype)
            if layer_cache is not None:
                # Base chunk was already committed on Loop 0!
                g_len = k_global_cur.shape[2]
                k_base_g = layer_cache.base.k_global[:, :, :g_len, :]
                v_base_g = layer_cache.base.v_global[:, :, :g_len, :]
                # Base stream for this call was stashed in base_kv_mem on Loop 0
                k_base_s = base_kv_mem[2]
                v_base_s = base_kv_mem[3]
            else:
                k_base_g, v_base_g = base_kv_mem[0], base_kv_mem[1]
                k_base_s, v_base_s = base_kv_mem[2], base_kv_mem[3]
            k_global_eff = (1.0 - gd) * k_base_g + gd * k_global_cur
            v_global_eff = (1.0 - gd) * v_base_g + gd * v_global_cur
            k_stream_eff = (1.0 - gd) * k_base_s + gd * k_stream
            v_stream_eff = (1.0 - gd) * v_base_s + gd * v_stream

        # 1. Global 2-to-1 Blended Long-Range Attention
        num_pairs = k_global_eff.shape[2] - 1
        q_positions = torch.arange(start_pos, start_pos + T, device=device)
        attn_mask = self._build_global_mask(q_positions, num_pairs, device)
        out_global = F.scaled_dot_product_attention(
            q, self._repeat_kv(k_global_eff), self._repeat_kv(v_global_eff),
            attn_mask=attn_mask.unsqueeze(0).unsqueeze(0),
            is_causal=False,
        )

        # 2. Crisp Local Unblended Window Attention over [max(0, t-W)..t]
        k_s_rep = self._repeat_kv(k_stream_eff)
        v_s_rep = self._repeat_kv(v_stream_eff)
        k_pad = F.pad(k_s_rep, (0, 0, W, 0))
        v_pad = F.pad(v_s_rep, (0, 0, W, 0))
        k_win = k_pad.unfold(dimension=2, size=W + 1, step=1)[:, :, tail_len_before:tail_len_before + T, :, :].transpose(-1, -2)
        v_win = v_pad.unfold(dimension=2, size=W + 1, step=1)[:, :, tail_len_before:tail_len_before + T, :, :].transpose(-1, -2)

        scale = 1.0 / math.sqrt(self.head_dim)
        local_scores = (q.unsqueeze(-2) * k_win).sum(dim=-1) * scale
        offsets = torch.arange(-W, 1, device=device).unsqueeze(0)
        valid_local = (q_positions.unsqueeze(1) + offsets) >= 0
        local_scores = local_scores.masked_fill(~valid_local.unsqueeze(0).unsqueeze(0), float("-inf"))
        local_probs = F.softmax(local_scores.float(), dim=-1).to(q.dtype)
        out_local = (local_probs.unsqueeze(-1) * v_win).sum(dim=-2)

        lg = torch.sigmoid(self.local_gate).to(q.dtype)
        out = (1.0 - lg) * out_global + lg * out_local
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_attn)
        out = self.wo(out)

        # Commit strictly to the active chunk (Base on Loop 0, Deep on final loop)
        if active_chunk is not None and ((loop_idx == 0 and commit_base) or (loop_idx > 0 and commit_deep)):
            active_chunk.n_pairs += n_new_pairs
            rem_start = 2 * n_new_pairs
            rem_len = S - rem_start
            active_chunk.k_tail[:, :, :rem_len, :].copy_(k_stream[:, :, rem_start:, :].detach())
            active_chunk.v_tail[:, :, :rem_len, :].copy_(v_stream[:, :, rem_start:, :].detach())
            active_chunk.tail_len = rem_len
            active_chunk.seq_len = start_pos + T

        return out


class SwiGLU(nn.Module):
    """Fused gate+up SwiGLU (optional GPU-resident INT8 weights)."""
    def __init__(self, d_model: int, d_ff: int, use_int8: bool = False):
        super().__init__()
        self.w13 = _make_linear(d_model, 2 * d_ff, bias=False, use_int8=use_int8)
        self.w2 = _make_linear(d_ff, d_model, bias=False, use_int8=use_int8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x3 = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(x1) * x3)


class BTTBlock(nn.Module):
    def __init__(self, cfg: BTTConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = CompressedBlendedAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, use_int8=cfg.use_int8_weights)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        start_pos: int = 0,
        loop_idx: int = 0,
        base_kv_mem: Optional[List[Optional[torch.Tensor]]] = None,
        deep_kv_mem: Optional[List[Optional[torch.Tensor]]] = None,
        layer_cache: Optional[LayerKVCache] = None,
        commit_base: bool = False,
        commit_deep: bool = False,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.attn_norm(x), cos, sin,
            start_pos=start_pos,
            loop_idx=loop_idx,
            base_kv_mem=base_kv_mem,
            deep_kv_mem=deep_kv_mem,
            layer_cache=layer_cache,
            commit_base=commit_base,
            commit_deep=commit_deep,
        )
        x = x + self.ffn(self.ffn_norm(x))
        return x


class BTTModel(nn.Module):
    def __init__(self, cfg: BTTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([BTTBlock(cfg) for _ in range(cfg.n_unique_layers)])

        self.loop_emb = nn.Parameter(torch.randn(cfg.n_loops, 1, 1, cfg.d_model) * 0.02)
        self.input_anchor_gate = nn.Parameter(torch.full((cfg.n_loops,), -2.0))

        self.draft_adapter = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.draft_norm = RMSNorm(cfg.d_model)

        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.d_attn // cfg.n_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, Int8Linear):
                std = 0.02
                if name.endswith(".wo") or name.endswith(".w2"):
                    std = 0.02 / math.sqrt(2.0 * self.cfg.n_unique_layers * self.cfg.n_loops)
                w = torch.empty((module.out_features, module.in_features), dtype=torch.float32)
                nn.init.normal_(w, mean=0.0, std=std)
                module.set_weight_from_fp32(w)
            elif isinstance(module, nn.Linear):
                std = 0.02
                if name.endswith(".wo") or name.endswith(".w2"):
                    std = 0.02 / math.sqrt(2.0 * self.cfg.n_unique_layers * self.cfg.n_loops)
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.draft_adapter.weight)

    def create_cache(self) -> SharedKVCache:
        return SharedKVCache(self.cfg.n_unique_layers, max_seq_len=self.cfg.max_seq_len, local_window=self.cfg.local_window)

    def count_parameters(self) -> int:
        """Total logical unique parameters (counting INT8 quantized weights properly)."""
        total = 0
        for p in self.parameters():
            if getattr(p, "_int8_owner", None) is not None:
                continue
            total += p.numel()
        for m in self.modules():
            if isinstance(m, Int8Linear):
                total += m.w_q.numel()
        return total

    def count_effective_parameters(self) -> int:
        """Effective parameter count = unique layer params x n_loops + non-looped embeddings/heads."""
        layer_params = 0
        for layer in self.layers:
            for p in layer.parameters():
                if getattr(p, "_int8_owner", None) is not None:
                    continue
                layer_params += p.numel()
            for m in layer.modules():
                if isinstance(m, Int8Linear):
                    layer_params += m.w_q.numel()
        non_layer = self.count_parameters() - layer_params
        return non_layer + layer_params * self.cfg.n_loops

    def weight_memory_bytes(self) -> int:
        total = 0
        for p in self.parameters():
            total += p.numel() * p.element_size()
        for m in self.modules():
            if isinstance(m, Int8Linear):
                total += m.weight_memory_bytes()
        return total

    def _run_loop_train(
        self,
        x: torch.Tensor,
        x0: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        loop_idx: int,
        n_base_tensors: int,
        *kv_flat: torch.Tensor,
    ):
        """Checkpoint-friendly single loop pass with Option B Base (read-only) + Deep KV."""
        x = x + self.loop_emb[loop_idx].to(x.dtype)
        if loop_idx > 0:
            anchor = torch.sigmoid(self.input_anchor_gate[loop_idx]).to(x.dtype)
            x = x + anchor * x0

        L = self.cfg.n_unique_layers
        base_in = kv_flat[:n_base_tensors]
        deep_in = kv_flat[n_base_tensors:]

        new_base_out = []
        new_deep_out = []
        has_deep = (len(deep_in) == 2 * L)

        for l_idx, layer in enumerate(self.layers):
            if loop_idx == 0:
                b_slot: List[Optional[torch.Tensor]] = [None, None, None, None]
                d_slot: List[Optional[torch.Tensor]] = [None, None]
            else:
                b_slot = [base_in[4 * l_idx + k] for k in range(4)]
                d_slot = [deep_in[2 * l_idx], deep_in[2 * l_idx + 1]] if has_deep else [None, None]

            x = layer(
                x, cos, sin,
                start_pos=0,
                loop_idx=loop_idx,
                base_kv_mem=b_slot,
                deep_kv_mem=d_slot,
                layer_cache=None,
                commit_base=False,
                commit_deep=False,
            )
            if loop_idx == 0:
                new_base_out.extend(b_slot)
            elif d_slot[0] is not None:
                new_deep_out.extend([d_slot[0], d_slot[1]])

        if loop_idx == 0:
            return (x, *new_base_out)
        return (x, *new_deep_out)

    def _chunked_loss(
        self,
        h_final: torch.Tensor,
        h_draft: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """128-token chunked LM-head CE + Draft CE + Draft KL (kills (B, T, V) VRAM spikes!)."""
        B, T, D = h_final.shape
        N = B * T
        hf = h_final.reshape(N, D)
        hd = h_draft.reshape(N, D)
        tg = targets.reshape(N)

        chunk = self.cfg.lm_head_chunk_size
        T_kl = self.cfg.draft_kl_temp
        total_valid = (tg != -100).sum().clamp(min=1)

        loss_main_sum = h_final.new_zeros((), dtype=torch.float32)
        loss_draft_ce_sum = h_final.new_zeros((), dtype=torch.float32)
        loss_draft_kl_sum = h_final.new_zeros((), dtype=torch.float32)

        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            t_c = tg[s:e]
            valid_c = (t_c != -100)
            n_val = valid_c.sum()
            if n_val == 0:
                continue

            l_final = self.lm_head(hf[s:e]).float()
            l_draft = self.lm_head(hd[s:e]).float()

            loss_main_sum = loss_main_sum + F.cross_entropy(l_final, t_c, ignore_index=-100, reduction="sum")
            loss_draft_ce_sum = loss_draft_ce_sum + F.cross_entropy(l_draft, t_c, ignore_index=-100, reduction="sum")

            # KL on valid tokens only
            lf_v = l_final[valid_c]
            ld_v = l_draft[valid_c]
            p_teacher = F.softmax(lf_v.detach() / T_kl, dim=-1)
            log_p_student = F.log_softmax(ld_v / T_kl, dim=-1)
            kl_c = F.kl_div(log_p_student, p_teacher, reduction="sum") * (T_kl * T_kl)
            loss_draft_kl_sum = loss_draft_kl_sum + kl_c

        loss_main = loss_main_sum / total_valid
        loss_draft_ce = loss_draft_ce_sum / total_valid
        loss_draft_kl = loss_draft_kl_sum / total_valid

        total_loss = (
            loss_main
            + self.cfg.draft_ce_weight * loss_draft_ce
            + self.cfg.draft_kl_weight * loss_draft_kl
        )
        metrics = {
            "loss_total": total_loss.item(),
            "loss_main": loss_main.item(),
            "loss_draft_ce": loss_draft_ce.item(),
            "loss_draft_kl": loss_draft_kl.item(),
        }
        return total_loss, metrics

    def resolve_loops(self, effort: Optional[str] = None, n_loops: Optional[int] = None) -> int:
        if n_loops is not None:
            return max(1, min(self.cfg.n_loops, n_loops))
        if effort is not None:
            key = effort.lower().strip()
            if key not in REASONING_EFFORT_LOOPS:
                raise ValueError(f"Unknown reasoning effort '{effort}'. Choose from {list(REASONING_EFFORT_LOOPS.keys())}")
            return max(1, min(self.cfg.n_loops, REASONING_EFFORT_LOOPS[key]))
        return self.cfg.n_loops

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        cache: Optional[SharedKVCache] = None,
        n_loops: Optional[int] = None,
        effort: Optional[str] = None,
        return_draft: bool = False,
        commit_cache: bool = True,
    ):
        B, T = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        assert start_pos + T <= self.cfg.max_seq_len, f"Seq len {start_pos + T} > {self.cfg.max_seq_len}"

        cos = self.rope_cos[start_pos:start_pos + T]
        sin = self.rope_sin[start_pos:start_pos + T]

        x0 = self.tok_emb(input_ids)
        x = x0
        loops_to_run = self.resolve_loops(effort=effort, n_loops=n_loops)
        h_draft = None

        use_ckpt = (self.training and self.cfg.grad_checkpoint and cache is None and x.requires_grad)

        if use_ckpt:
            base_flat: Tuple[torch.Tensor, ...] = ()
            deep_flat: Tuple[torch.Tensor, ...] = ()
            for loop_idx in range(loops_to_run):
                out = checkpoint(
                    self._run_loop_train,
                    x, x0, cos, sin, loop_idx, len(base_flat), *base_flat, *deep_flat,
                    use_reentrant=False,
                )
                x = out[0]
                if loop_idx == 0:
                    base_flat = out[1:]
                else:
                    deep_flat = out[1:]
                if loop_idx == 0 and (targets is not None or return_draft or loops_to_run == 1):
                    h_draft = self.draft_norm(x + self.draft_adapter(x))
        else:
            base_mems: List[List[Optional[torch.Tensor]]] = [[None, None, None, None] for _ in range(self.cfg.n_unique_layers)]
            deep_mems: List[List[Optional[torch.Tensor]]] = [[None, None] for _ in range(self.cfg.n_unique_layers)]
            for loop_idx in range(loops_to_run):
                is_last_loop = (loop_idx == loops_to_run - 1)
                x = x + self.loop_emb[loop_idx].to(x.dtype)
                if loop_idx > 0:
                    anchor = torch.sigmoid(self.input_anchor_gate[loop_idx]).to(x.dtype)
                    x = x + anchor * x0

                for l_idx, layer in enumerate(self.layers):
                    l_cache = None if cache is None else cache.layers[l_idx]
                    x = layer(
                        x, cos, sin,
                        start_pos=start_pos,
                        loop_idx=loop_idx,
                        base_kv_mem=base_mems[l_idx],
                        deep_kv_mem=deep_mems[l_idx],
                        layer_cache=l_cache,
                        commit_base=(commit_cache and loop_idx == 0 and cache is not None),
                        commit_deep=(commit_cache and is_last_loop and loop_idx > 0 and cache is not None),
                    )

                if loop_idx == 0 and (targets is not None or return_draft or loops_to_run == 1):
                    h_draft = self.draft_norm(x + self.draft_adapter(x))

        if loops_to_run == 1 and return_draft:
            return self.lm_head(h_draft)

        h_final = self.final_norm(x)

        if targets is not None:
            # 128-token chunked LM-head loss -> zero (B, T, V) VRAM spike!
            total_loss, metrics = self._chunked_loss(h_final, h_draft, targets)
            return None, total_loss, metrics

        final_logits = self.lm_head(h_final)
        if return_draft:
            return final_logits, self.lm_head(h_draft)
        return final_logits

    @torch.no_grad()
    def generate_standard(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        effort: Optional[str] = None,
    ) -> Tuple[torch.Tensor, SharedKVCache]:
        loops = self.resolve_loops(effort=effort)
        use_draft = (loops == 1)
        cache = self.create_cache()
        logits = self.forward(prompt_ids, cache=cache, n_loops=loops, return_draft=use_draft, commit_cache=True)
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        out = [prompt_ids, next_tok]

        for _ in range(max_new_tokens - 1):
            logits = self.forward(next_tok, cache=cache, n_loops=loops, return_draft=use_draft, commit_cache=True)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            out.append(next_tok)

        return torch.cat(out, dim=1), cache

    @torch.no_grad()
    def generate_speculative(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        gamma: int = 5,
        effort: Optional[str] = None,
        eos_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, SharedKVCache, dict]:
        loops = self.resolve_loops(effort=effort)
        if loops == 1:
            cache = self.create_cache()
            logits = self.forward(prompt_ids, cache=cache, n_loops=1, return_draft=True, commit_cache=True)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            out = [prompt_ids]
            if eos_id is None or next_tok.item() != eos_id:
                out.append(next_tok)
                for _ in range(max_new_tokens - 1):
                    logits = self.forward(next_tok, cache=cache, n_loops=1, return_draft=True, commit_cache=True)
                    next_tok = logits[:, -1:, :].argmax(dim=-1)
                    if eos_id is not None and next_tok.item() == eos_id:
                        break
                    out.append(next_tok)
            return torch.cat(out, dim=1), cache, {"total_drafted": 0, "total_accepted": 0, "acceptance_rate": 1.0, "verify_steps": 0, "effort_loops": 1}

        cache = self.create_cache()
        logits = self.forward(prompt_ids, cache=cache, n_loops=loops, commit_cache=True)
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        if eos_id is not None and next_tok.item() == eos_id:
            return prompt_ids, cache, {"total_drafted": 0, "total_accepted": 0, "acceptance_rate": 1.0, "verify_steps": 0, "effort_loops": loops}
        generated = [next_tok]

        total_drafted = 0
        total_accepted = 0
        verify_steps = 0

        while len(generated) < max_new_tokens:
            remaining = max_new_tokens - len(generated)
            k_draft = min(gamma, remaining - 1)
            if k_draft <= 0:
                logits = self.forward(next_tok, cache=cache, n_loops=loops, commit_cache=True)
                next_tok = logits[:, -1:, :].argmax(dim=-1)
                if eos_id is None or next_tok.item() != eos_id:
                    generated.append(next_tok)
                break

            snap = cache.snapshot()

            # 1. Fast Loop-0 drafting (reads ONLY clean Base KV chunk!)
            draft_tokens = []
            curr = next_tok
            for _ in range(k_draft):
                d_logits = self.forward(curr, cache=cache, n_loops=1, return_draft=True, commit_cache=True)
                d_tok = d_logits[:, -1:, :].argmax(dim=-1)
                draft_tokens.append(d_tok)
                curr = d_tok

            cache.restore(snap)

            # 2. Single parallel verification pass at chosen effort depth
            verify_input = torch.cat([next_tok] + draft_tokens, dim=1)
            v_logits = self.forward(verify_input, cache=cache, n_loops=loops, commit_cache=True)
            v_preds = v_logits.argmax(dim=-1)
            verify_steps += 1
            total_drafted += k_draft

            accepted = 0
            for i in range(k_draft):
                if v_preds[0, i].item() == draft_tokens[i][0, 0].item():
                    accepted += 1
                else:
                    break
            total_accepted += accepted

            if accepted < k_draft:
                accepted_prefix = verify_input[:, :1 + accepted]
                cache.restore(snap)
                _ = self.forward(accepted_prefix, cache=cache, n_loops=loops, commit_cache=True)

            hit_eos = False
            for i in range(accepted):
                if eos_id is not None and draft_tokens[i][0, 0].item() == eos_id:
                    hit_eos = True
                    break
                generated.append(draft_tokens[i])
            if hit_eos:
                break
            bonus_tok = v_preds[:, accepted:accepted + 1]
            if eos_id is not None and bonus_tok[0, 0].item() == eos_id:
                break
            generated.append(bonus_tok)
            next_tok = bonus_tok

        all_tokens = torch.cat([prompt_ids] + generated[:max_new_tokens], dim=1)
        stats = {
            "total_drafted": total_drafted,
            "total_accepted": total_accepted,
            "acceptance_rate": (total_accepted / max(1, total_drafted)),
            "verify_steps": verify_steps,
            "effort_loops": loops,
        }
        return all_tokens, cache, stats
