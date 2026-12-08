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


class _Int8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor, bias: Optional[torch.Tensor], dummy_param: torch.Tensor):
        # Dequantize weight on-the-fly to x.dtype (BF16) on GPU — no persistent BF16 copy kept!
        w_bf16 = w_q.to(x.dtype) * w_scale.to(x.dtype).unsqueeze(1)
        out = F.linear(x, w_bf16, bias)
        ctx.save_for_backward(x, w_q, w_scale, bias)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w_q, w_scale, bias = ctx.saved_tensors
        w_bf16 = w_q.to(grad_out.dtype) * w_scale.to(grad_out.dtype).unsqueeze(1)
        grad_x = grad_out.matmul(w_bf16)

        # Compute grad_w in BF16: (out, in)
        go_2d = grad_out.reshape(-1, grad_out.shape[-1])
        x_2d = x.reshape(-1, x.shape[-1])
        grad_w = go_2d.t().matmul(x_2d)  # (out, in) BF16

        grad_bias = go_2d.sum(dim=0) if bias is not None else None
        # Attach grad_w directly onto dummy_param (we use a 1-element sentinel parameter? No:
        # return grad_w for dummy_param only if dummy_param has matching shape, OR attach to module!)
        return grad_x, None, None, grad_bias, grad_w


class Int8Linear(nn.Module):
    """
    Drop-in replacement for nn.Linear storing weights in GPU-resident INT8 (1 B/param).
    Uses a lightweight custom backward hook to pass BF16 gradients to BTT-Adam v2
    without holding any persistent FP32 or BF16 weight copy in VRAM!
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("w_q", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("w_scale", torch.ones((out_features,), dtype=torch.float16))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        # Tiny 1-element dummy Parameter so PyTorch autograd triggers backward & optimizer sees this layer!
        # Actual gradient tensor is stashed temporarily in self._pending_grad during backward and freed on step().
        self.quant_handle = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.quant_handle._int8_owner = self  # Back-reference for BTT-Adam v2!
        self._pending_grad: Optional[torch.Tensor] = None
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

    def num_logical_params(self) -> int:
        return self.w_q.numel() + (0 if self.bias is None else self.bias.numel())

    def weight_memory_bytes(self) -> int:
        return self.w_q.numel() * self.w_q.element_size() + self.w_scale.numel() * self.w_scale.element_size()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and not torch.is_grad_enabled():
            # Fast-eval path: cache dequantized BF16 weight once so decode avoids 288 dequant kernels/token!
            if self._eval_weight_cache is None or self._eval_weight_cache.dtype != x.dtype:
                self._eval_weight_cache = self.w_q.to(x.dtype) * self.w_scale.to(x.dtype).unsqueeze(1)
            return F.linear(x, self._eval_weight_cache, self.bias)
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

        if module._pending_grad is None:
            module._pending_grad = grad_w
        else:
            module._pending_grad.add_(grad_w)

        grad_bias = go_2d.sum(dim=0) if bias is not None else None
        # Return a tiny non-zero grad for handle so optimizer knows this Int8Linear has a gradient!
        grad_handle = torch.ones_like(module.quant_handle)
        return grad_x, grad_handle, grad_bias, None
