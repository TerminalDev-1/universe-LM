# Copyright (c) 2026 Talmeez Ahmad
"""
Stock Modern Transformer Baseline (RMSNorm + SwiGLU + RoPE + GQA + Fused Causal SDPA)
for apples-to-apples head-to-head benchmarking against BTT v1.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import RMSNorm, SwiGLU, build_rope_cache, apply_rope


@dataclass
class StockConfig:
    vocab_size: int = 50257
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1408
    n_layers: int = 6
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    tie_embeddings: bool = True


class StockKVCache:
    def __init__(self, n_layers: int):
        self.k: List[Optional[torch.Tensor]] = [None] * n_layers
        self.v: List[Optional[torch.Tensor]] = [None] * n_layers
        self.seq_len: int = 0

    def memory_bytes(self) -> int:
        total = 0
        for t in self.k + self.v:
            if t is not None:
                total += t.numel() * t.element_size()
        return total


class StockAttention(nn.Module):
    def __init__(self, cfg: StockConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        B, H_kv, S, D = x.shape
        return x.unsqueeze(2).expand(B, H_kv, self.n_rep, S, D).reshape(B, H_kv * self.n_rep, S, D)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Optional[StockKVCache] = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if cache is not None:
            if cache.k[layer_idx] is None:
                cache.k[layer_idx] = k.detach()
                cache.v[layer_idx] = v.detach()
            else:
                cache.k[layer_idx] = torch.cat([cache.k[layer_idx], k.detach()], dim=2)
                cache.v[layer_idx] = torch.cat([cache.v[layer_idx], v.detach()], dim=2)
            k_full = cache.k[layer_idx]
            v_full = cache.v[layer_idx]
            is_causal = (T > 1 and cache.seq_len == 0)
        else:
            k_full, v_full = k, v
            is_causal = True

        k_rep = self._repeat_kv(k_full)
        v_rep = self._repeat_kv(v_full)

        out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=is_causal)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.wo(out)


class StockBlock(nn.Module):
    def __init__(self, cfg: StockConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = StockAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(self, x, cos, sin, cache=None, layer_idx=0):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache=cache, layer_idx=layer_idx)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class StockTransformer(nn.Module):
    def __init__(self, cfg: StockConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([StockBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = 0.02
                if name.endswith(".wo") or name.endswith(".w2"):
                    std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def create_cache(self) -> StockKVCache:
        return StockKVCache(self.cfg.n_layers)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        cache: Optional[StockKVCache] = None,
    ):
        B, T = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        cos = self.rope_cos[start_pos:start_pos + T]
        sin = self.rope_sin[start_pos:start_pos + T]

        x = self.tok_emb(input_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache=cache, layer_idx=i)

        if cache is not None:
            cache.seq_len = start_pos + T

        logits = self.lm_head(self.final_norm(x))
        if targets is None:
            return logits

        loss = F.cross_entropy(logits.view(-1, self.cfg.vocab_size), targets.view(-1), ignore_index=-100)
        return logits, loss, {"loss_main": loss.item()}

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int) -> Tuple[torch.Tensor, StockKVCache]:
        cache = self.create_cache()
        logits = self.forward(prompt_ids, cache=cache)
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        out = [prompt_ids, next_tok]
        for _ in range(max_new_tokens - 1):
            logits = self.forward(next_tok, cache=cache)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            out.append(next_tok)
        return torch.cat(out, dim=1), cache
