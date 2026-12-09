# Copyright (c) 2026 Talmeez Ahmad
"""
GPU-Resident INT8 Quantized Linear Layer for Universe-LM v4 (Zero PCIe Offloading).

Stores 2D weight matrices directly in GPU VRAM as per-row scaled INT8 (1 byte/param
instead of 2 bytes/param for BF16 or 4 bytes/param for FP32).
- Forward & backward dequantize on-the-fly in BF16 on RTX Tensor Cores.
- Backward computes grad_w cleanly via custom autograd.Function, storing grad on a
  tiny proxy or directly updating via BTT-Adam v2's stochastic INT8 weight update.
"""

from typing import Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_per_row_int8(w_fp32: torch.Tensor, stochastic: bool = False):
    """Per-output-channel symmetric INT8 quantization (1 byte/param + negligible FP16 row scale)."""
    scale = w_fp32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0  # (out, 1)
    scaled = w_fp32 / scale
    if stochastic:
        # Unbiased stochastic rounding to nearest integer
        floor_v = torch.floor(scaled)
        prob = scaled - floor_v
        q = floor_v + (torch.rand_like(prob) < prob).float()
    else:
        q = torch.round(scaled)
    w_q = q.clamp(-127.0, 127.0).to(torch.int8)
    return w_q, scale.squeeze(1).to(torch.float16)


def quantize_blocks_int4_fast(t_bf16: torch.Tensor, block_size: int = 128):
    """Fast BF16-native packed INT4 quantization (~0.515 B/param, BF16 scale prevents FP16 underflow)."""
    flat = t_bf16.reshape(-1)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    scale = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) * (1.0 / 7.0)
    u = (torch.round(blocks / scale).clamp(-7.0, 7.0) + 7.0).to(torch.uint8)
    packed = u[:, 0::2] | (u[:, 1::2] << 4)
    return packed, scale.squeeze(1).to(torch.bfloat16)


def dequantize_blocks_int4_bf16(packed: torch.Tensor, scale: torch.Tensor, shape: tuple, dtype=torch.bfloat16) -> torch.Tensor:
    lo = (packed & 0x0F).to(dtype) - 7.0
    hi = ((packed >> 4) & 0x0F).to(dtype) - 7.0
    unpacked = torch.stack((lo, hi), dim=-1).reshape(packed.shape[0], -1)
    out = (unpacked * scale.to(dtype).unsqueeze(1)).reshape(-1)
    numel = 1
    for s in shape:
        numel *= s
    return out[:numel].view(shape)


def quantize_per_row_int8_fast(t_bf16: torch.Tensor):
    """Fast BF16-native per-row INT8 quantization (1 B/param, BF16 scale prevents FP16 underflow)."""
    scale = t_bf16.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) * (1.0 / 127.0)
    q = torch.round(t_bf16 / scale).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale.squeeze(1).to(torch.bfloat16)


class Int8Linear(nn.Module):
    """
    Drop-in replacement for nn.Linear storing weights in GPU-resident INT8 (1 B/param).
    Uses a lightweight custom backward hook to pass quantized/BF16 gradients to BTT-Adam v2
    without holding any persistent FP32 or BF16 weight copy in VRAM!
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False, grad_bits: int = 4):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grad_bits = grad_bits
        self.cache_eval_weights: bool = False  # Opt-in only so mid-training eval() never OOMs on 1B-3B!
        self.register_buffer("w_q", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("w_scale", torch.ones((out_features,), dtype=torch.float16))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        # Tiny 1-element dummy Parameter so PyTorch autograd triggers backward & optimizer sees this layer!
        # Accumulated gradient is stored packed in INT4 (~0.515 B/param) or INT8 (1 B/param)
        # and freed immediately on opt.step().
        self.quant_handle = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.quant_handle._int8_owner = self  # Back-reference for BTT-Adam v2!
        self._pending_grad_q: Optional[torch.Tensor] = None
        self._pending_grad_scale: Optional[torch.Tensor] = None
        self._eval_weight_cache: Optional[torch.Tensor] = None

        # Standard normal init -> quantize immediately
        w_init = torch.empty((out_features, in_features), dtype=torch.float32)
        nn.init.normal_(w_init, mean=0.0, std=0.02)
        self.set_weight_from_fp32(w_init)

    def train(self, mode: bool = True):
        if mode:
            self._eval_weight_cache = None
        return super().train(mode)

    @torch.no_grad()
    def set_weight_from_fp32(self, w_fp32: torch.Tensor, stochastic: bool = False):
        self._eval_weight_cache = None
        wq, ws = quantize_per_row_int8(w_fp32, stochastic=stochastic)
        self.w_q.copy_(wq)
        self.w_scale.copy_(ws)

    def dequantize_fp32(self) -> torch.Tensor:
        return self.w_q.float() * self.w_scale.float().unsqueeze(1)

    @torch.no_grad()
    def accumulate_grad(self, grad_w: torch.Tensor):
        """Accumulate grad_w into BF16 (grad_bits=16), INT8 (grad_bits=8), or packed INT4 (grad_bits=4)."""
        if self.grad_bits == 16:
            if self._pending_grad_q is None:
                self._pending_grad_q = grad_w
            else:
                self._pending_grad_q.add_(grad_w)
            return

        if self.grad_bits == 4:
            if self._pending_grad_q is None:
                gq, gs = quantize_blocks_int4_fast(grad_w, block_size=128)
            else:
                acc = dequantize_blocks_int4_bf16(self._pending_grad_q, self._pending_grad_scale, self.w_q.shape, dtype=grad_w.dtype)
                acc.add_(grad_w)
                gq, gs = quantize_blocks_int4_fast(acc, block_size=128)
        else:
            if self._pending_grad_q is None:
                gq, gs = quantize_per_row_int8_fast(grad_w)
            else:
                acc = self._pending_grad_q.to(grad_w.dtype) * self._pending_grad_scale.to(grad_w.dtype).unsqueeze(1)
                acc.add_(grad_w)
                gq, gs = quantize_per_row_int8_fast(acc)
        self._pending_grad_q = gq
        self._pending_grad_scale = gs

    @torch.no_grad()
    def pop_grad_fp32(self) -> Optional[torch.Tensor]:
        if self._pending_grad_q is None:
            return None
        if self.grad_bits == 16:
            g_f = self._pending_grad_q.float()
        elif self.grad_bits == 4:
            g_f = dequantize_blocks_int4_bf16(self._pending_grad_q, self._pending_grad_scale, self.w_q.shape, dtype=torch.float32)
        else:
            g_f = self._pending_grad_q.float() * self._pending_grad_scale.float().unsqueeze(1)
        self._pending_grad_q = None
        self._pending_grad_scale = None
        return g_f

    @torch.no_grad()
    def clear_grad(self):
        self._pending_grad_q = None
        self._pending_grad_scale = None

    def num_logical_params(self) -> int:
        return self.w_q.numel() + (0 if self.bias is None else self.bias.numel())

    def weight_memory_bytes(self) -> int:
        return self.w_q.numel() * self.w_q.element_size() + self.w_scale.numel() * self.w_scale.element_size()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and not torch.is_grad_enabled():
            if self.cache_eval_weights:
                if self._eval_weight_cache is None or self._eval_weight_cache.dtype != x.dtype:
                    self._eval_weight_cache = self.w_q.to(x.dtype) * self.w_scale.to(x.dtype).unsqueeze(1)
                return F.linear(x, self._eval_weight_cache, self.bias)
            w = self.w_q.to(x.dtype) * self.w_scale.to(x.dtype).unsqueeze(1)
            return F.linear(x, w, self.bias)
        return _Int8LinearModuleFn.apply(x, self.quant_handle, self.bias, self)


class _Int8LinearModuleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, handle: torch.Tensor, bias: Optional[torch.Tensor], module: Int8Linear):
        w_bf16 = module.w_q.to(x.dtype) * module.w_scale.to(x.dtype).unsqueeze(1)
        out = F.linear(x, w_bf16, bias)
        ctx.save_for_backward(x, bias)
        ctx.module = module
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, bias = ctx.saved_tensors
        module: Int8Linear = ctx.module
        w_bf16 = module.w_q.to(grad_out.dtype) * module.w_scale.to(grad_out.dtype).unsqueeze(1)
        grad_x = grad_out.matmul(w_bf16)

        go_2d = grad_out.reshape(-1, grad_out.shape[-1])
        x_2d = x.reshape(-1, x.shape[-1])
        grad_w = go_2d.t().matmul(x_2d)  # (out, in) BF16
        module.accumulate_grad(grad_w)
        del grad_w

        grad_bias = go_2d.sum(dim=0) if bias is not None else None
        # Return a tiny non-zero grad for handle so optimizer knows this Int8Linear has a gradient!
        grad_handle = torch.ones_like(module.quant_handle)
        return grad_x, grad_handle, grad_bias, None
