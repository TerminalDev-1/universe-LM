# Copyright (c) 2026 Talmeez Ahmad
"""
Universe-LM v5 (Compressed Latent Attention + Native Integrated Drafting + Adaptive Looping):
1. Attention (Full T x T Multi-Head Latent Attention with Decoupled RoPE):
   - Keeps 100% exact token-by-token T x T attention (ZERO T/2 pair-blending,
     full d_model attention width).
   - Compresses each token's K and V into a SINGLE compact latent vector c_kv
     plus one tiny shared RoPE position key k_rope -> huge KV cache savings on
     an 8 GB GPU while running native fused FlashAttention / SDPA on prefill
     and training.
   - Decode Matrix Absorption: at single-token decode (T=1), folds W_uk into
     Q_nope so we attend directly against the compact latent cache c_kv without
     ever materializing expanded K/V tensors in VRAM.
2. Anti-Contamination 2-Chunk Latent Cache (Base Latent + Deep Latent):
   - Chunk 1 (Base Latent): Written ONCE on Loop 0, strictly READ-ONLY afterward.
   - Chunk 2 (Deep Latent): Refined on Loops 1..K-1, blended via learned per-head
     gate. If a token exits early on Loop 0 during adaptive decode, its Deep slot
     inherits its Base latent cleanly.
3. Native Integrated Drafting & Adaptive Looping (Zero Separate Draft Head):
   - No draft_adapter or separate draft head! Every loop reads out directly
     through the exact same final_norm + lm_head.
   - Learned per-token halt_gate predicts halting probability at each loop,
     trained with differentiable Ponder-weighted 128-token chunked cross-entropy
     + target-loop regularization.
   - Supports:
       (a) generate_adaptive(): easy tokens exit early at Loop 1 natively,
           hard tokens automatically loop deeper (Loops 2..K).
       (b) generate_speculative(): lossless self-speculative decoding using
           Loop 1 natively through the shared lm_head.
       (c) generate_standard(): fixed-depth reasoning effort (low/medium/high/max).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .model import RMSNorm, build_rope_cache, apply_rope, _make_linear, REASONING_EFFORT_LOOPS
from .quant import Int8Linear


@dataclass
class UniverseV5Config:
    vocab_size: int = 50257
    d_model: int = 384
    n_heads: int = 6
    d_nope: int = 48            # Content Q/K dim per head
    d_rope: int = 16            # Decoupled RoPE position dim per head (d_nope + d_rope = 64)
    d_v: int = 64               # Value dim per head (n_heads * d_v = 384 == full d_model)
    d_latent: int = 64          # Single compressed KV latent vector size per token (verified winner vs 96)
    d_q_latent: int = 0         # Optional low-rank Q compression (0 = direct projection)
    d_ff: int = 1088            # SwiGLU FFN width (per expert when n_experts > 1)
    n_experts: int = 1          # 1 = dense SwiGLU; >1 (e.g. 8) = standard Sparse SwiGLU MoE
    n_experts_active: int = 2   # Top-K active experts per token when n_experts > 1
    moe_aux_loss_weight: float = 0.01  # Standard Switch/Mixtral load-balancing aux loss
    n_unique_layers: int = 6
    n_loops: int = 3            # Supports 1..n_loops (adaptive or fixed)
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    # Adaptive looping & integrated drafting
    target_loops: float = 2.0   # Target expected loop count for halting prior
    halt_loss_weight: float = 0.02
    final_loop_anchor: float = 0.85  # Mix: 0.85 * final_loop_CE + 0.15 * ponder_weighted_CE
    grad_checkpoint: bool = True
    lm_head_chunk_size: int = 128
    use_int8_weights: bool = False
    grad_bits: int = 4          # 16 (fastest BF16), 8 (INT8), or 4 (packed INT4 for 3B+ pure VRAM)
    tie_embeddings: bool = True

    @property
    def qk_head_dim(self) -> int:
        return self.d_nope + self.d_rope


class LatentChunk:
    """Static pre-allocated compressed latent cache for one chunk (Base or Deep)."""

    def __init__(self, max_seq_len: int = 2048):
        self.max_seq_len = max_seq_len
        self.c_kv: Optional[torch.Tensor] = None    # (B, max_seq_len, d_latent)
        self.k_rope: Optional[torch.Tensor] = None  # (B, max_seq_len, d_rope)
        self.seq_len: int = 0

    def ensure_allocated(self, B: int, d_latent: int, d_rope: int, device, dtype):
        if self.c_kv is None:
            self.c_kv = torch.empty((B, self.max_seq_len, d_latent), device=device, dtype=dtype)
            self.k_rope = torch.empty((B, self.max_seq_len, d_rope), device=device, dtype=dtype)

    def snapshot(self) -> int:
        return self.seq_len

    def restore(self, snap: int):
        self.seq_len = snap

    def memory_bytes(self) -> int:
        if self.c_kv is None or self.seq_len == 0:
            return 0
        B = self.c_kv.shape[0]
        d_lat = self.c_kv.shape[2]
        d_r = self.k_rope.shape[2]
        return B * self.seq_len * (d_lat + d_r) * self.c_kv.element_size()


class LayerLatentCache:
    """Anti-contamination 2-chunk latent cache (Base Latent + Deep Latent)."""

    def __init__(self, max_seq_len: int = 2048):
        self.base = LatentChunk(max_seq_len=max_seq_len)
        self.deep = LatentChunk(max_seq_len=max_seq_len)

    def snapshot(self):
        return (self.base.snapshot(), self.deep.snapshot())

    def restore(self, snap):
        self.base.restore(snap[0])
        self.deep.restore(snap[1])

    def memory_bytes(self) -> int:
        return self.base.memory_bytes() + self.deep.memory_bytes()


class SharedLatentCache:
    """Cross-loop shared compressed latent KV cache across all unique layers."""

    def __init__(self, n_unique_layers: int, max_seq_len: int = 2048):
        self.layers: List[LayerLatentCache] = [
            LayerLatentCache(max_seq_len=max_seq_len) for _ in range(n_unique_layers)
        ]

    @property
    def seq_len(self) -> int:
        return self.layers[0].base.seq_len if self.layers else 0

    def snapshot(self):
        return [lc.snapshot() for lc in self.layers]

    def restore(self, snap):
        for lc, s in zip(self.layers, snap):
            lc.restore(s)

    def memory_bytes(self) -> int:
        return sum(lc.memory_bytes() for lc in self.layers)


class Attention(nn.Module):
    """
    Full T x T Multi-Head Latent Attention with Decoupled RoPE
    and Decode-Time Matrix Absorption.
    """

    def __init__(self, cfg: UniverseV5Config):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.d_nope = cfg.d_nope
        self.d_rope = cfg.d_rope
        self.d_v = cfg.d_v
        self.d_latent = cfg.d_latent
        self.qk_head_dim = cfg.qk_head_dim
        self.scale = 1.0 / math.sqrt(self.qk_head_dim)
        i8 = cfg.use_int8_weights
        gb = cfg.grad_bits

        # Query projection (optional low-rank bottleneck for huge models)
        if cfg.d_q_latent > 0:
            self.wq_a = _make_linear(cfg.d_model, cfg.d_q_latent, bias=False, use_int8=i8, grad_bits=gb)
            self.q_norm = RMSNorm(cfg.d_q_latent)
            self.wq_b = _make_linear(cfg.d_q_latent, cfg.n_heads * self.qk_head_dim, bias=False, use_int8=i8, grad_bits=gb)
            self.wq = None
        else:
            self.wq = _make_linear(cfg.d_model, cfg.n_heads * self.qk_head_dim, bias=False, use_int8=i8, grad_bits=gb)
            self.wq_a = None
            self.q_norm = None
            self.wq_b = None

        # Fused KV latent compression + decoupled shared RoPE key
        self.wkv_a = _make_linear(cfg.d_model, cfg.d_latent + cfg.d_rope, bias=False, use_int8=i8, grad_bits=gb)
        self.kv_norm = RMSNorm(cfg.d_latent)

        # Up-projections from compressed latent c_kv -> per-head K_nope and V
        self.w_uk = _make_linear(cfg.d_latent, cfg.n_heads * cfg.d_nope, bias=False, use_int8=i8, grad_bits=gb)
        self.w_uv = _make_linear(cfg.d_latent, cfg.n_heads * cfg.d_v, bias=False, use_int8=i8, grad_bits=gb)

        # Output projection (full width n_heads * d_v -> d_model)
        self.wo = _make_linear(cfg.n_heads * cfg.d_v, cfg.d_model, bias=False, use_int8=i8, grad_bits=gb)

        # Cross-loop latent refinement & Base/Deep blend gates (anti-contamination)
        self.latent_refine_gate = nn.Parameter(torch.full((1, 1, cfg.d_latent), -1.0))
        self.deep_blend_gate = nn.Parameter(torch.full((1, 1, cfg.d_latent), -1.0))
        self.rope_blend_gate = nn.Parameter(torch.full((1, 1, cfg.d_rope), -2.0))

    def _get_weight(self, linear: nn.Module, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(linear, Int8Linear):
            if linear.cache_eval_weights and linear._eval_weight_cache is not None and linear._eval_weight_cache.dtype == dtype:
                return linear._eval_weight_cache
            return linear.w_q.to(dtype) * linear.w_scale.to(dtype).unsqueeze(1)
        return linear.weight.to(dtype)

    def _project_q(self, x: torch.Tensor) -> torch.Tensor:
        if self.wq is not None:
            return self.wq(x)
        return self.wq_b(self.q_norm(self.wq_a(x)))

    def _decode_absorbed(
        self,
        q_nope: torch.Tensor,   # (B, H, 1, d_nope)
        q_rope: torch.Tensor,   # (B, H, 1, d_rope)
        c_kv: torch.Tensor,     # (B, S, d_latent)
        k_rope: torch.Tensor,   # (B, S, d_rope)
    ) -> torch.Tensor:
        """
        Matrix-absorbed single-token decode:
        Never expands c_kv into full K/V tensors across the sequence length S!
        Mathematically identical to full SDPA:
          scores = ((q_nope @ W_uk) @ c_kv^T + q_rope @ k_rope^T) * scale
          out    = (softmax(scores) @ c_kv) @ W_uv^T
        """
        B, H, _, _ = q_nope.shape
        dtype = q_nope.dtype

        # W_uk: (H * d_nope, d_latent) -> (H, d_nope, d_latent)
        w_uk = self._get_weight(self.w_uk, dtype).view(H, self.d_nope, self.d_latent)
        # W_uv: (H * d_v, d_latent) -> (H, d_v, d_latent)
        w_uv = self._get_weight(self.w_uv, dtype).view(H, self.d_v, self.d_latent)

        # Absorb W_uk into Q_nope: (B, H, d_nope) x (H, d_nope, d_latent) -> (B, H, d_latent)
        q_abs = torch.einsum("bhd,hdl->bhl", q_nope.squeeze(2), w_uk)

        # Content scores directly against compressed c_kv: (B, H, S)
        scores_nope = torch.einsum("bhl,bsl->bhs", q_abs, c_kv)
        # Position scores against shared k_rope: (B, H, S)
        scores_rope = torch.einsum("bhr,bsr->bhs", q_rope.squeeze(2), k_rope)
        scores = (scores_nope + scores_rope) * self.scale

        attn = F.softmax(scores.float(), dim=-1).to(dtype)  # (B, H, S)

        # Attend in latent space: (B, H, S) x (B, S, d_latent) -> (B, H, d_latent)
        o_lat = torch.einsum("bhs,bsl->bhl", attn, c_kv)

        # Decompress ONCE for the single output token: (B, H, d_latent) x (H, d_v, d_latent) -> (B, H, d_v)
        out = torch.einsum("bhl,hvl->bhv", o_lat, w_uv)
        return out.reshape(B, 1, H * self.d_v)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        start_pos: int = 0,
        loop_idx: int = 0,
        base_mem: Optional[List[Optional[torch.Tensor]]] = None,
        deep_mem: Optional[List[Optional[torch.Tensor]]] = None,
        layer_cache: Optional[LayerLatentCache] = None,
        commit_base: bool = False,
        commit_deep: bool = False,
        mirror_base_to_deep: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        H = self.n_heads
        device = x.device
        dtype = x.dtype

        # 1. Project Q and split into content (q_nope) + position (q_rope)
        q = self._project_q(x).view(B, T, H, self.qk_head_dim).transpose(1, 2)  # (B, H, T, d_nope+d_rope)
        q_nope, q_rope = q.split([self.d_nope, self.d_rope], dim=-1)

        # 2. Project x -> single compressed latent c_kv + shared k_rope
        kv_a = self.wkv_a(x)
        c_kv_cur, k_rope_cur = kv_a.split([self.d_latent, self.d_rope], dim=-1)
        c_kv_cur = self.kv_norm(c_kv_cur)  # (B, T, d_latent)

        # 3. Apply exact full-resolution RoPE to q_rope and k_rope
        cos = rope_cos[start_pos:start_pos + T]
        sin = rope_sin[start_pos:start_pos + T]
        q_rope = apply_rope(q_rope, cos, sin)
        k_rope_cur = apply_rope(k_rope_cur.unsqueeze(1), cos, sin).squeeze(1)  # (B, T, d_rope)

        # 4. Refine deep latent across Loops 1..K-1 (in-memory for current tokens)
        if loop_idx > 0 and deep_mem is not None:
            if deep_mem[0] is None:
                deep_mem[0] = c_kv_cur
                deep_mem[1] = k_rope_cur
            else:
                alpha = torch.sigmoid(self.latent_refine_gate).to(dtype)
                c_kv_cur = deep_mem[0] + alpha * (c_kv_cur - deep_mem[0])
                deep_mem[0] = c_kv_cur
                deep_mem[1] = k_rope_cur

        # 5. Assemble full sequence [0 .. start_pos + T) from static latent cache if present
        if layer_cache is not None:
            layer_cache.base.ensure_allocated(B, self.d_latent, self.d_rope, device, dtype)
            layer_cache.deep.ensure_allocated(B, self.d_latent, self.d_rope, device, dtype)
            end_pos = start_pos + T

            if loop_idx == 0:
                layer_cache.base.c_kv[:, start_pos:end_pos, :] = c_kv_cur
                layer_cache.base.k_rope[:, start_pos:end_pos, :] = k_rope_cur
                if mirror_base_to_deep:
                    # Early-exit token: mirror base latent into deep slot so future deep loops stay clean
                    layer_cache.deep.c_kv[:, start_pos:end_pos, :] = c_kv_cur
                    layer_cache.deep.k_rope[:, start_pos:end_pos, :] = k_rope_cur
                if commit_base:
                    layer_cache.base.seq_len = end_pos
                    if mirror_base_to_deep:
                        layer_cache.deep.seq_len = end_pos

                c_kv_eff = layer_cache.base.c_kv[:, :end_pos, :]
                k_rope_eff = layer_cache.base.k_rope[:, :end_pos, :]
            else:
                layer_cache.deep.c_kv[:, start_pos:end_pos, :] = c_kv_cur
                layer_cache.deep.k_rope[:, start_pos:end_pos, :] = k_rope_cur
                if commit_deep:
                    layer_cache.deep.seq_len = end_pos

                base_c = layer_cache.base.c_kv[:, :end_pos, :]
                deep_c = layer_cache.deep.c_kv[:, :end_pos, :]
                base_r = layer_cache.base.k_rope[:, :end_pos, :]
                deep_r = layer_cache.deep.k_rope[:, :end_pos, :]

                g_c = torch.sigmoid(self.deep_blend_gate).to(dtype)
                g_r = torch.sigmoid(self.rope_blend_gate).to(dtype)
                c_kv_eff = base_c + g_c * (deep_c - base_c)
                k_rope_eff = base_r + g_r * (deep_r - base_r)
        else:
            # Training / full-sequence pass without cache
            if loop_idx == 0:
                if base_mem is not None:
                    base_mem[0] = c_kv_cur
                    base_mem[1] = k_rope_cur
                c_kv_eff = c_kv_cur
                k_rope_eff = k_rope_cur
            else:
                assert base_mem is not None and base_mem[0] is not None
                g_c = torch.sigmoid(self.deep_blend_gate).to(dtype)
                g_r = torch.sigmoid(self.rope_blend_gate).to(dtype)
                c_kv_eff = base_mem[0] + g_c * (c_kv_cur - base_mem[0])
                k_rope_eff = base_mem[1] + g_r * (k_rope_cur - base_mem[1])

        # 6. Attention execution:
        #    - Single-token decode (T == 1, no grad): Matrix-absorbed latent decode (zero KV expansion!)
        #    - Training / prefill / multi-token verify: Native fused FlashAttention / SDPA at full T x T!
        if T == 1 and not torch.is_grad_enabled():
            out_flat = self._decode_absorbed(q_nope, q_rope, c_kv_eff, k_rope_eff)
            return self.wo(out_flat)

        S = c_kv_eff.shape[1]
        k_nope = self.w_uk(c_kv_eff).view(B, S, H, self.d_nope).transpose(1, 2)  # (B, H, S, d_nope)
        v = self.w_uv(c_kv_eff).view(B, S, H, self.d_v).transpose(1, 2)          # (B, H, S, d_v)
        k_rope_exp = k_rope_eff.unsqueeze(1).expand(B, H, S, self.d_rope)        # (B, H, S, d_rope)

        q_full = torch.cat([q_nope, q_rope], dim=-1)      # (B, H, T, d_nope+d_rope)
        k_full = torch.cat([k_nope, k_rope_exp], dim=-1)  # (B, H, S, d_nope+d_rope)

        if start_pos == 0 and S == T:
            if attn_mask is not None:
                # Document-boundary causal mask (prevents cross-doc attention in packed sequences)
                out = F.scaled_dot_product_attention(q_full, k_full, v, attn_mask=attn_mask, is_causal=False)
            else:
                # Pure causal full-sequence FlashAttention / SDPA (zero custom mask!)
                out = F.scaled_dot_product_attention(q_full, k_full, v, is_causal=True)
        else:
            # Multi-token continuation / speculative verify chunk: causal relative to start_pos
            q_pos = torch.arange(start_pos, start_pos + T, device=device)
            k_pos = torch.arange(0, S, device=device)
            causal_mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # (T, S)
            out = F.scaled_dot_product_attention(q_full, k_full, v, attn_mask=causal_mask)

        out = out.transpose(1, 2).contiguous().view(B, T, H * self.d_v)
        return self.wo(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, use_int8: bool = False, grad_bits: int = 4):
        super().__init__()
        self.d_ff = d_ff
        self.w13 = _make_linear(d_model, 2 * d_ff, bias=False, use_int8=use_int8, grad_bits=grad_bits)
        self.w2 = _make_linear(d_ff, d_model, bias=False, use_int8=use_int8, grad_bits=grad_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x3 = self.w13(x).split(self.d_ff, dim=-1)
        return self.w2(F.silu(x1) * x3)


class SwiGLUMoE(nn.Module):
    """Standard Mixtral/DeepSeek-style Sparse SwiGLU Mixture-of-Experts (Single-Sort Fast Dispatch)."""

    def __init__(self, d_model: int, d_ff: int, n_experts: int, top_k: int = 2, use_int8: bool = False, grad_bits: int = 4):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = min(top_k, n_experts)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(d_model, d_ff, use_int8=use_int8, grad_bits=grad_bits) for _ in range(n_experts)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)  # (N, D)
        N = x_flat.shape[0]
        K = self.top_k

        router_logits = self.router(x_flat)  # (N, E)
        probs = F.softmax(router_logits.float(), dim=-1)  # (N, E)
        top_w, top_idx = torch.topk(probs, k=K, dim=-1)  # (N, K)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(x.dtype)

        # Standard Switch/Mixtral load-balancing auxiliary loss: E * sum(f_i * P_i)
        flat_experts = top_idx.reshape(-1)  # (N*K,)
        counts = torch.bincount(flat_experts, minlength=self.n_experts)  # (E,)
        f_i = counts.float() / float(N * K)
        P_i = probs.mean(dim=0)
        aux_loss = self.n_experts * (f_i * P_i).sum()

        # Single-sort dispatch: 1 CPU-GPU transfer for counts instead of E separate torch.where() syncs!
        order = torch.argsort(flat_experts)
        tok_order = order // K
        w_sorted = top_w.reshape(-1)[order].unsqueeze(-1)
        x_sorted = x_flat[tok_order]
        out_sorted = torch.empty_like(x_sorted)

        counts_list = counts.tolist()
        offset = 0
        for e_idx, cnt in enumerate(counts_list):
            if cnt == 0:
                continue
            end = offset + cnt
            out_sorted[offset:end] = self.experts[e_idx](x_sorted[offset:end]) * w_sorted[offset:end]
            offset = end

        out_flat = torch.zeros_like(x_flat)
        out_flat.index_add_(0, tok_order, out_sorted)
        return out_flat.view(B, T, D), aux_loss


class UniverseV5Block(nn.Module):
    def __init__(self, cfg: UniverseV5Config):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.is_moe = cfg.n_experts > 1
        if self.is_moe:
            self.ffn = SwiGLUMoE(
                cfg.d_model, cfg.d_ff, n_experts=cfg.n_experts,
                top_k=cfg.n_experts_active, use_int8=cfg.use_int8_weights, grad_bits=cfg.grad_bits,
            )
        else:
            self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, use_int8=cfg.use_int8_weights, grad_bits=cfg.grad_bits)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        start_pos: int = 0,
        loop_idx: int = 0,
        base_mem: Optional[List[Optional[torch.Tensor]]] = None,
        deep_mem: Optional[List[Optional[torch.Tensor]]] = None,
        layer_cache: Optional[LayerLatentCache] = None,
        commit_base: bool = False,
        commit_deep: bool = False,
        mirror_base_to_deep: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(
            self.attn_norm(x),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            start_pos=start_pos,
            loop_idx=loop_idx,
            base_mem=base_mem,
            deep_mem=deep_mem,
            layer_cache=layer_cache,
            commit_base=commit_base,
            commit_deep=commit_deep,
            mirror_base_to_deep=mirror_base_to_deep,
            attn_mask=attn_mask,
        )
        if self.is_moe:
            ffn_out, aux_loss = self.ffn(self.ffn_norm(x))
            x = x + ffn_out
        else:
            x = x + self.ffn(self.ffn_norm(x))
            aux_loss = x.new_zeros((), dtype=torch.float32)
        return x, aux_loss


class UniverseV5Model(nn.Module):
    """
    Universe-LM v5: Compressed Latent Attention (Full T x T)
    + Native Integrated Drafting (Zero Separate Draft Head)
    + Adaptive Looping (Learned Per-Token Halting Gate)
    + Optional Sparse SwiGLU MoE.
    """

    def __init__(self, cfg: UniverseV5Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([UniverseV5Block(cfg) for _ in range(cfg.n_unique_layers)])

        # Per-loop identity & input anchor
        self.loop_emb = nn.Parameter(torch.randn(cfg.n_loops, 1, 1, cfg.d_model) * 0.02)
        self.input_anchor_gate = nn.Parameter(torch.full((cfg.n_loops,), -2.0))

        # Native Adaptive Looping Halting Gate (tiny: d_model -> 1)
        self.halt_gate = nn.Linear(cfg.d_model, 1, bias=True)

        # ONE shared output head across ALL loops (zero separate draft head / adapter!)
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.d_rope, cfg.rope_theta)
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
        # Initialize halt_gate bias slightly negative so early training explores all loops cleanly
        nn.init.zeros_(self.halt_gate.weight)
        nn.init.constant_(self.halt_gate.bias, -0.5)

    def create_cache(self) -> SharedLatentCache:
        return SharedLatentCache(self.cfg.n_unique_layers, max_seq_len=self.cfg.max_seq_len)

    def enable_eval_weight_cache(self, enabled: bool = True):
        """Opt-in BF16 eval weight caching for fast standalone inference (keep False during training eval)."""
        for m in self.modules():
            if isinstance(m, Int8Linear):
                m.cache_eval_weights = enabled
                if not enabled:
                    m._eval_weight_cache = None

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

    def count_effective_parameters(self, n_loops: Optional[int] = None) -> int:
        """Effective parameter count = unique layer params x n_loops + non-looped embeddings/heads."""
        loops = n_loops if n_loops is not None else self.cfg.n_loops
        layer_params = 0
        for layer in self.layers:
            for p in layer.parameters():
                if getattr(p, "_int8_owner", None) is not None:
                    continue
                layer_params += p.numel()
            for m in layer.modules():
                if isinstance(m, Int8Linear):
                    layer_params += m.w_q.numel()
        return self.count_parameters() + layer_params * (loops - 1)

    def count_active_parameters(self, n_loops: Optional[int] = None) -> int:
        """Active parameters per token (counting only Top-K active MoE experts, x n_loops if specified)."""
        total_unique = self.count_parameters()
        if self.cfg.n_experts <= 1:
            return total_unique if n_loops is None else self.count_effective_parameters(n_loops)
        # Subtract inactive expert params per unique layer
        inactive_experts = self.cfg.n_experts - min(self.cfg.n_experts_active, self.cfg.n_experts)
        one_expert_params = 0
        e0 = self.layers[0].ffn.experts[0]
        for p in e0.parameters():
            if getattr(p, "_int8_owner", None) is not None:
                continue
            one_expert_params += p.numel()
        for m in e0.modules():
            if isinstance(m, Int8Linear):
                one_expert_params += m.w_q.numel()
        active_unique = total_unique - self.cfg.n_unique_layers * inactive_experts * one_expert_params
        if n_loops is None or n_loops == 1:
            return active_unique
        non_layer = total_unique - (self.count_effective_parameters(2) - total_unique)
        active_layer = active_unique - non_layer
        return active_unique + active_layer * (n_loops - 1)

    def weight_memory_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters()) + sum(
            b.numel() * b.element_size()
            for name, b in self.named_buffers()
            if name.endswith(".w_q") or name.endswith(".w_scale")
        )

    def _run_loop(
        self,
        x: torch.Tensor,
        x0: torch.Tensor,
        loop_idx: int,
        start_pos: int,
        base_mems: List[List[Optional[torch.Tensor]]],
        deep_mems: List[List[Optional[torch.Tensor]]],
        cache: Optional[SharedLatentCache],
        commit_base: bool,
        commit_deep: bool,
        mirror_base_to_deep: bool = False,
    ) -> torch.Tensor:
        anchor = torch.sigmoid(self.input_anchor_gate[loop_idx]).to(x.dtype)
        x = x + self.loop_emb[loop_idx].to(x.dtype) + anchor * x0
        for i, layer in enumerate(self.layers):
            lc = cache.layers[i] if cache is not None else None
            x, _ = layer(
                x,
                rope_cos=self.rope_cos,
                rope_sin=self.rope_sin,
                start_pos=start_pos,
                loop_idx=loop_idx,
                base_mem=base_mems[i],
                deep_mem=deep_mems[i],
                layer_cache=lc,
                commit_base=commit_base,
                commit_deep=commit_deep,
                mirror_base_to_deep=mirror_base_to_deep,
            )
        return x

    def _run_layer_pure(
        self,
        layer_idx: int,
        loop_idx: int,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        *lat_in: torch.Tensor,
    ):
        """Pure-functional single-layer pass for per-layer gradient checkpointing."""
        layer = self.layers[layer_idx]
        if loop_idx == 0:
            b_slot: List[Optional[torch.Tensor]] = [None, None]
            d_slot: List[Optional[torch.Tensor]] = [None, None]
        else:
            b_slot = [lat_in[0], lat_in[1]]
            d_slot = [lat_in[2], lat_in[3]] if len(lat_in) == 4 else [None, None]

        x, aux_loss = layer(
            x,
            rope_cos=self.rope_cos,
            rope_sin=self.rope_sin,
            start_pos=0,
            loop_idx=loop_idx,
            base_mem=b_slot,
            deep_mem=d_slot,
            layer_cache=None,
            commit_base=False,
            commit_deep=False,
            mirror_base_to_deep=False,
            attn_mask=attn_mask,
        )
        if loop_idx == 0:
            return x, b_slot[0], b_slot[1], aux_loss
        return x, d_slot[0], d_slot[1], aux_loss

    def _chunked_per_token_ce(
        self,
        h: torch.Tensor,        # (B, T, D)
        targets: torch.Tensor,  # (B, T)
    ) -> torch.Tensor:
        """Memory-flat per-token CE loss (B, T) via 128-token chunked LM-head."""
        B, T, _ = h.shape
        chunk = self.cfg.lm_head_chunk_size
        losses = []
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            h_c = self.final_norm(h[:, s:e, :])
            logits_c = self.lm_head(h_c)
            ce_c = F.cross_entropy(
                logits_c.float().reshape(-1, logits_c.size(-1)),
                targets[:, s:e].reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(B, e - s)
            losses.append(ce_c)
        return torch.cat(losses, dim=1)  # (B, T)

    def _compute_halting_distribution(self, h_list: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Given hidden states from each loop [h_0, ..., h_{K-1}], compute:
          q: (K, B, T) halting probability distribution summing to 1 across K
          exp_loops: (B, T) expected loop count in [1, K]
        """
        K = len(h_list)
        B, T, _ = h_list[0].shape
        device = h_list[0].device

        q_list = []
        survive = torch.ones((B, T), device=device, dtype=torch.float32)
        for k in range(K):
            if k < K - 1:
                lam = torch.sigmoid(self.halt_gate(self.final_norm(h_list[k])).float().squeeze(-1))
                q_k = survive * lam
                survive = survive * (1.0 - lam)
            else:
                q_k = survive
            q_list.append(q_k)

        q = torch.stack(q_list, dim=0)  # (K, B, T)
        loop_nums = torch.arange(1, K + 1, device=device, dtype=torch.float32).view(K, 1, 1)
        exp_loops = (q * loop_nums).sum(dim=0)  # (B, T)
        return q, exp_loops

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        cache: Optional[SharedLatentCache] = None,
        n_loops: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        return_draft: bool = False,
        commit_cache: bool = True,
        eos_id: Optional[int] = None,
    ):
        if reasoning_effort is not None:
            if reasoning_effort not in REASONING_EFFORT_LOOPS:
                raise ValueError(f"Unknown reasoning_effort={reasoning_effort!r}")
            loops = min(REASONING_EFFORT_LOOPS[reasoning_effort], self.cfg.n_loops)
        else:
            loops = n_loops if n_loops is not None else self.cfg.n_loops
        start_pos = cache.seq_len if cache is not None else 0

        # Optional document-boundary causal mask for sequence-packed training
        doc_attn_mask: Optional[torch.Tensor] = None
        if eos_id is not None and cache is None:
            T_seq = idx.shape[1]
            is_eos = (idx == eos_id)
            doc_id = torch.zeros_like(idx)
            doc_id[:, 1:] = is_eos[:, :-1].cumsum(dim=1)
            causal = torch.ones((T_seq, T_seq), device=idx.device, dtype=torch.bool).tril()
            doc_attn_mask = (doc_id.unsqueeze(2) == doc_id.unsqueeze(1)).unsqueeze(1) & causal
            if targets is not None:
                targets = targets.masked_fill(is_eos, -100)

        x0 = self.tok_emb(idx)
        x = x0
        use_ckpt = self.cfg.grad_checkpoint and self.training and cache is None
        h_list: List[torch.Tensor] = []

        total_aux_loss = x.new_zeros((), dtype=torch.float32)
        if cache is None:
            # Pure-functional PER-LAYER checkpointing path (1 layer active in VRAM at a time!)
            L = self.cfg.n_unique_layers
            base_per_layer: List[Tuple[torch.Tensor, torch.Tensor]] = []
            deep_per_layer: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * L

            for k in range(loops):
                anchor = torch.sigmoid(self.input_anchor_gate[k]).to(x.dtype)
                x = x + self.loop_emb[k].to(x.dtype) + anchor * x0

                for i in range(L):
                    if k == 0:
                        in_lat: Tuple[torch.Tensor, ...] = ()
                    else:
                        bc, br = base_per_layer[i]
                        if deep_per_layer[i] is not None:
                            dc, dr = deep_per_layer[i]
                            in_lat = (bc, br, dc, dr)
                        else:
                            in_lat = (bc, br)

                    if use_ckpt:
                        x, out_c, out_r, l_aux = checkpoint(
                            lambda cur_x, *lf, li=i, lk=k: self._run_layer_pure(li, lk, cur_x, doc_attn_mask, *lf),
                            x, *in_lat,
                            use_reentrant=False,
                        )
                    else:
                        x, out_c, out_r, l_aux = self._run_layer_pure(i, k, x, doc_attn_mask, *in_lat)

                    total_aux_loss = total_aux_loss + l_aux
                    if k == 0:
                        base_per_layer.append((out_c, out_r))
                    else:
                        deep_per_layer[i] = (out_c, out_r)
                h_list.append(x)
        else:
            base_mems: List[List[Optional[torch.Tensor]]] = [[None, None] for _ in range(self.cfg.n_unique_layers)]
            deep_mems: List[List[Optional[torch.Tensor]]] = [[None, None] for _ in range(self.cfg.n_unique_layers)]
            for k in range(loops):
                c_base = commit_cache and (k == 0)
                c_deep = commit_cache and (k == loops - 1) and (loops > 1)
                mirror = commit_cache and (k == 0) and (loops == 1)
                x = self._run_loop(
                    x, x0, k, start_pos, base_mems, deep_mems, cache, c_base, c_deep, mirror
                )
                h_list.append(x)

        if targets is not None:
            # Native integrated training across ALL loops through the EXACT SAME final_norm + lm_head!
            valid = (targets != -100).float()
            denom = valid.sum().clamp(min=1.0)

            ce_per_loop = [self._chunked_per_token_ce(h_k, targets) for h_k in h_list]  # K x (B, T)
            ce_stack = torch.stack(ce_per_loop, dim=0)  # (K, B, T)

            q, exp_loops = self._compute_halting_distribution(h_list)  # (K, B, T), (B, T)
            loss_ponder = ((q * ce_stack).sum(dim=0) * valid).sum() / denom
            loss_final = (ce_per_loop[-1] * valid).sum() / denom
            loss_loop0 = (ce_per_loop[0] * valid).sum() / denom

            # Target-loop budget regularization (keeps adaptive halting well-calibrated)
            mean_loops = (exp_loops * valid).sum() / denom
            loss_halt = (mean_loops - self.cfg.target_loops).pow(2)

            a = self.cfg.final_loop_anchor
            mean_aux = total_aux_loss / max(1, loops * self.cfg.n_unique_layers)
            loss = (
                a * loss_final
                + (1.0 - a) * loss_ponder
                + self.cfg.halt_loss_weight * loss_halt
                + (self.cfg.moe_aux_loss_weight * mean_aux if self.cfg.n_experts > 1 else 0.0)
            )

            metrics = {
                "loss_total": loss.item(),
                "loss_main": loss_final.item(),
                "loss_ponder": loss_ponder.item(),
                "loss_draft_ce": loss_loop0.item(),
                "mean_loops": mean_loops.item(),
                "loop0_halt_pct": (((q[0] * valid).sum() / denom).item() * 100.0),
                "moe_aux": mean_aux.item(),
            }
            return None, loss, metrics

        logits = self.lm_head(self.final_norm(h_list[-1]))
        if return_draft:
            draft_logits = self.lm_head(self.final_norm(h_list[0]))
            return logits, draft_logits
        return logits

    @torch.no_grad()
    def generate_standard(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int,
        n_loops: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Tuple[torch.Tensor, SharedLatentCache]:
        """Fixed-depth decode (low/medium/high/max)."""
        self.eval()
        cache = self.create_cache()
        max_new = min(max_new_tokens, max(0, self.cfg.max_seq_len - prompt.shape[1]))
        if max_new <= 0:
            return prompt, cache
        logits = self(prompt, cache=cache, n_loops=n_loops, reasoning_effort=reasoning_effort, commit_cache=True)
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        out = [prompt, next_tok]
        for _ in range(max_new - 1):
            logits = self(next_tok, cache=cache, n_loops=n_loops, reasoning_effort=reasoning_effort, commit_cache=True)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            out.append(next_tok)
        return torch.cat(out, dim=1), cache

    @torch.no_grad()
    def generate_adaptive(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int,
        halt_threshold: float = 0.5,
        max_loops: Optional[int] = None,
        eos_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, SharedLatentCache, Dict[str, float]]:
        """
        True Adaptive Looping Early-Exit Decode:
        - Prefills prompt at full depth.
        - For each generated token, runs Loop 0 first; checks halt_gate probability.
        - If cumulative halt probability >= halt_threshold (easy token), exits IMMEDIATELY
          and mirrors Base latent -> Deep latent cleanly.
        - Otherwise continues to Loop 1, 2, ... up to max_loops (hard token).
        """
        self.eval()
        K = max_loops if max_loops is not None else self.cfg.n_loops
        cache = self.create_cache()
        max_new = min(max_new_tokens, max(0, self.cfg.max_seq_len - prompt.shape[1]))
        if max_new <= 0:
            return prompt, cache, {"avg_loops": 0.0, "max_loops": K, "loop_hist": [0] * K, "early_exit_pct": 0.0}

        # Full-depth prefill of the prompt
        logits = self(prompt, cache=cache, n_loops=K, commit_cache=True)
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        out = [prompt, next_tok]

        loops_used: List[int] = []
        loop_hist = [0] * K

        for _ in range(max_new - 1):
            if eos_id is not None and next_tok[0, 0].item() == eos_id:
                break
            start_pos = cache.seq_len
            x0 = self.tok_emb(next_tok)
            x = x0
            base_mems: List[List[Optional[torch.Tensor]]] = [[None, None] for _ in range(self.cfg.n_unique_layers)]
            deep_mems: List[List[Optional[torch.Tensor]]] = [[None, None] for _ in range(self.cfg.n_unique_layers)]

            cum_halt = 0.0
            survive = 1.0
            used_k = K

            for k in range(K):
                # Run loop k (don't commit deep yet until we know whether we halt)
                c_base = (k == 0)
                x = self._run_loop(
                    x, x0, k, start_pos, base_mems, deep_mems, cache,
                    commit_base=c_base, commit_deep=False, mirror_base_to_deep=False,
                )

                if k < K - 1:
                    lam = torch.sigmoid(self.halt_gate(self.final_norm(x)).float()).item()
                    q_k = survive * lam
                    cum_halt += q_k
                    survive *= (1.0 - lam)
                    if cum_halt >= halt_threshold:
                        used_k = k + 1
                        # Commit deep cache cleanly: if halted at Loop 0, mirror base -> deep
                        end_pos = start_pos + 1
                        for lc in cache.layers:
                            if k == 0:
                                lc.deep.c_kv[:, start_pos:end_pos, :] = lc.base.c_kv[:, start_pos:end_pos, :]
                                lc.deep.k_rope[:, start_pos:end_pos, :] = lc.base.k_rope[:, start_pos:end_pos, :]
                            lc.deep.seq_len = end_pos
                        break
                else:
                    # Final loop: commit deep cache
                    end_pos = start_pos + 1
                    for lc in cache.layers:
                        lc.deep.seq_len = end_pos
                    used_k = K

            loops_used.append(used_k)
            loop_hist[used_k - 1] += 1
            logits = self.lm_head(self.final_norm(x))
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            out.append(next_tok)

        avg_loops = sum(loops_used) / max(1, len(loops_used))
        stats = {
            "avg_loops": avg_loops,
            "max_loops": K,
            "loop_hist": loop_hist,
            "early_exit_pct": 100.0 * sum(1 for u in loops_used if u < K) / max(1, len(loops_used)),
        }
        return torch.cat(out, dim=1), cache, stats

    @torch.no_grad()
    def generate_speculative(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int,
        gamma: int = 5,
        n_loops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, SharedLatentCache, Dict[str, float]]:
        """
        Lossless Native Self-Speculative Decoding (zero separate draft head!):
        Uses Loop 0 -> shared final_norm + lm_head to draft gamma tokens, then
        verifies in one parallel multi-token full-depth pass.
        """
        self.eval()
        loops = n_loops if n_loops is not None else self.cfg.n_loops
        cache = self.create_cache()
        max_new = min(max_new_tokens, max(0, self.cfg.max_seq_len - prompt.shape[1]))
        if max_new <= 0:
            return prompt, cache, {"total_drafted": 0, "total_accepted": 0, "acceptance_rate": 0.0, "verify_calls": 0}

        logits = self(prompt, cache=cache, n_loops=loops, commit_cache=True)
        first_tok = logits[:, -1:, :].argmax(dim=-1)
        generated = [first_tok]
        remaining = max_new - 1

        total_drafted = 0
        total_accepted = 0
        verify_calls = 0

        while remaining > 0:
            space_left = self.cfg.max_seq_len - cache.seq_len - 1
            if space_left <= 0:
                break
            k_draft = min(gamma, remaining, space_left)
            snap = cache.snapshot()

            draft_tokens = []
            cur = generated[-1]
            for _ in range(k_draft):
                # Loop 0 only, reads/writes Base Latent strictly
                d_logits = self(cur, cache=cache, n_loops=1, commit_cache=True)
                nxt = d_logits[:, -1:, :].argmax(dim=-1)
                draft_tokens.append(nxt)
                cur = nxt

            cache.restore(snap)
            verify_in = torch.cat([generated[-1]] + draft_tokens, dim=1)  # (1, k_draft + 1)
            v_logits = self(verify_in, cache=cache, n_loops=loops, commit_cache=True)
            v_preds = v_logits.argmax(dim=-1)  # (1, k_draft + 1)
            verify_calls += 1
            total_drafted += k_draft

            accepted = 0
            for j in range(k_draft):
                if v_preds[0, j].item() == draft_tokens[j][0, 0].item():
                    generated.append(draft_tokens[j])
                    accepted += 1
                else:
                    generated.append(v_preds[:, j:j + 1])
                    break
            else:
                if remaining > k_draft:
                    generated.append(v_preds[:, k_draft:k_draft + 1])

            total_accepted += accepted
            produced = min(remaining, accepted + 1)
            remaining -= produced

            # Rewind cache to exact accepted prefix (prompt + len(generated) - 1)
            target_len = prompt.shape[1] + len(generated) - 1
            for lc in cache.layers:
                lc.base.seq_len = target_len
                lc.deep.seq_len = target_len

            if len(generated) > max_new_tokens:
                generated = generated[:max_new_tokens]
                break

        stats = {
            "total_drafted": total_drafted,
            "total_accepted": total_accepted,
            "acceptance_rate": total_accepted / max(1, total_drafted),
            "verify_calls": verify_calls,
        }
        return torch.cat([prompt] + generated, dim=1), cache, stats
