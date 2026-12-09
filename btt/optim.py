# Copyright (c) 2026 Talmeez Ahmad
"""
BTT-Adam v2: Forked, 8-GB-GPU-Optimized AdamW Optimizer for Universe-LM v4.

Upgrades over stock FP32 AdamW (16 bytes/param -> ~0.52 B/param optimizer state!):
1. Factored Second Moment (row + col variance for 2D matrices, ~0.01 B/param).
2. Packed INT4 Quantized First Moment (2 signed 4-bit ints per byte, ~0.51 B/param!
   Optional INT8 mode via momentum_bits=8 for ~1.01 B/param).
3. Native BF16 Stochastic Rounding AND Direct GPU-Resident INT8 Weight Updates
   (eliminates 4 B/param FP32 master weights completely).
4. Cautious Weight Updates (masks steps where momentum disagrees with gradient sign,
   density clamped >= 0.25).
"""

from typing import Iterable, Tuple
import math
import torch
from torch.optim import Optimizer
from .quant import Int8Linear, quantize_per_row_int8


def _stochastic_round_fp32_to_bf16(x_fp32: torch.Tensor) -> torch.Tensor:
    """Unbiased stochastic rounding from float32 to bfloat16 using lower-16-bit dithering."""
    x_i32 = x_fp32.contiguous().view(torch.int32)
    rand = torch.randint(0, 1 << 16, x_i32.shape, device=x_i32.device, dtype=torch.int32)
    rounded_i32 = (x_i32 + rand) & (-65536)
    return rounded_i32.view(torch.float32).to(torch.bfloat16)


def _quantize_int8_blocks(x: torch.Tensor, block_size: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    flat = x.reshape(-1)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad > 0:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    scale = blocks.abs().amax(dim=-1).clamp(min=1e-12) / 127.0
    q = torch.round(blocks / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale.to(torch.float16)


def _dequantize_int8_blocks(q: torch.Tensor, scale: torch.Tensor, orig_shape: torch.Size) -> torch.Tensor:
    vals = q.float() * scale.float().unsqueeze(-1)
    numel = math.prod(orig_shape)
    return vals.reshape(-1)[:numel].view(orig_shape)


def _quantize_int4_blocks(x: torch.Tensor, block_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Symmetric per-block INT4 quantization packed 2 values per uint8 byte!
    Range: [-7, +7] mapped to unsigned nibble [0, 14] via +7 offset.
    Memory: 0.5 bytes/param + 2/128 = 0.0156 bytes/param scale = 0.5156 B/param!
    """
    flat = x.reshape(-1)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad > 0:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    scale = blocks.abs().amax(dim=-1).clamp(min=1e-12) / 7.0
    q = torch.round(blocks / scale.unsqueeze(-1)).clamp(-7.0, 7.0).to(torch.int16) + 7  # [0..14]
    q_u8 = q.to(torch.uint8)
    packed = (q_u8[:, 0::2] & 0x0F) | ((q_u8[:, 1::2] & 0x0F) << 4)  # (n_blocks, block_size // 2)
    return packed, scale.to(torch.float16)


def _dequantize_int4_blocks(packed: torch.Tensor, scale: torch.Tensor, orig_shape: torch.Size) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.float32) - 7.0
    hi = ((packed >> 4) & 0x0F).to(torch.float32) - 7.0
    # Interleave back to (n_blocks, block_size)
    unpacked = torch.stack([lo, hi], dim=-1).flatten(-2)
    vals = unpacked * scale.float().unsqueeze(-1)
    numel = math.prod(orig_shape)
    return vals.reshape(-1)[:numel].view(orig_shape)


class BTTAdam(Optimizer):
    """
    BTT-Adam v2 — Forked AdamW for 8 GB GPUs and Universe-LM Looped Transformers.
    Supports:
      - momentum_bits=4 (packed INT4, ~0.52 B/param, ~15x smaller than FP32 AdamW!)
      - momentum_bits=8 (per-block INT8, ~1.01 B/param, ~7.8x smaller than FP32 AdamW)
      - Native BF16 weights with stochastic rounding
      - GPU-resident Int8Linear layers (updates w_q/w_scale directly in-place!)
    """
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        cautious: bool = True,
        momentum_bits: int = 4,
        block_size: int = 128,
        min_quant_numel: int = 1024,
        max_grad_norm: float = 1.0,
    ):
        assert momentum_bits in (4, 8), "momentum_bits must be 4 or 8"
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            cautious=cautious,
            momentum_bits=momentum_bits,
            block_size=block_size,
            min_quant_numel=min_quant_numel,
            max_grad_norm=max_grad_norm,
        )
        super().__init__(params, defaults)

    def zero_grad(self, set_to_none: bool = True):
        super().zero_grad(set_to_none=set_to_none)
        for group in self.param_groups:
            for p in group["params"]:
                owner = getattr(p, "_int8_owner", None)
                if owner is not None:
                    owner.clear_grad()

    def state_memory_bytes(self) -> int:
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
        return total

    def _compute_update(self, state: dict, shape: torch.Size, numel: int, g_f: torch.Tensor, group: dict):
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        cautious = group["cautious"]
        m_bits = group["momentum_bits"]
        block_size = group["block_size"]
        min_quant_numel = group["min_quant_numel"]

        use_quant_m = (numel >= min_quant_numel)
        use_factored_v = (len(shape) == 2 and min(shape) >= 16)

        if len(state) == 0:
            state["step"] = 0
            if use_quant_m:
                n_blocks = (numel + block_size - 1) // block_size
                if m_bits == 4:
                    # 0x77 = (7 | (7 << 4)), which unpacks to (7 - 7) = 0.0!
                    state["m_q"] = torch.full((n_blocks, block_size // 2), 0x77, dtype=torch.uint8, device=g_f.device)
                else:
                    state["m_q"] = torch.zeros((n_blocks, block_size), dtype=torch.int8, device=g_f.device)
                state["m_scale"] = torch.zeros((n_blocks,), dtype=torch.float16, device=g_f.device)
            else:
                state["m"] = torch.zeros(shape, dtype=torch.float32, device=g_f.device)

            if use_factored_v:
                state["v_row"] = torch.zeros(shape[0], dtype=torch.float32, device=g_f.device)
                state["v_col"] = torch.zeros(shape[1], dtype=torch.float32, device=g_f.device)
            else:
                state["v"] = torch.zeros(shape, dtype=torch.float32, device=g_f.device)

        state["step"] += 1
        step = state["step"]

        # 1. First moment (INT4 packed or INT8 or FP32)
        if use_quant_m:
            if m_bits == 4:
                m = _dequantize_int4_blocks(state["m_q"], state["m_scale"], shape)
                m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                q_m, s_m = _quantize_int4_blocks(m, block_size=block_size)
            else:
                m = _dequantize_int8_blocks(state["m_q"], state["m_scale"], shape)
                m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                q_m, s_m = _quantize_int8_blocks(m, block_size=block_size)
            state["m_q"].copy_(q_m)
            state["m_scale"].copy_(s_m)
        else:
            m = state["m"]
            m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)

        # 2. Second moment (factored row/col for 2D matrices, exact FP32 for 1D)
        if use_factored_v:
            g2 = g_f.pow(2)
            v_row = state["v_row"]
            v_col = state["v_col"]
            v_row.mul_(beta2).add_(g2.mean(dim=1), alpha=1.0 - beta2)
            v_col.mul_(beta2).add_(g2.mean(dim=0), alpha=1.0 - beta2)
            denom_scale = v_row.mean().clamp(min=1e-30)
            v = (v_row.unsqueeze(1) * v_col.unsqueeze(0)) / denom_scale
        else:
            v = state["v"]
            v.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)

        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        m_hat = m / bc1
        v_hat = v / bc2

        update = m_hat / (v_hat.sqrt().add_(eps))

        # 3. Cautious update masking (density clamped >= 0.25)
        if cautious:
            mask = (m_hat * g_f > 0).float()
            density = mask.mean().clamp(min=0.25)
            update.mul_(mask).div_(density)

        return update

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]

            for p in group["params"]:
                owner: Int8Linear = getattr(p, "_int8_owner", None)
                if owner is not None:
                    g_f = owner.pop_grad_fp32()
                    if g_f is None:
                        continue
                    p.grad = None
                    max_gn = group.get("max_grad_norm", 0.0)
                    if max_gn and max_gn > 0.0:
                        gn = g_f.norm()
                        if not torch.isfinite(gn):
                            continue
                        if gn > max_gn:
                            g_f.mul_(max_gn / (gn + 1e-6))
                    update = self._compute_update(self.state[p], owner.w_q.shape, owner.w_q.numel(), g_f, group)
                    w_f = owner.dequantize_fp32()
                    if wd != 0.0:
                        w_f.mul_(1.0 - lr * wd)
                    w_f.add_(update, alpha=-lr)
                    owner.set_weight_from_fp32(w_f, stochastic=True)
                    continue

                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("BTTAdam does not support sparse gradients")

                g_f = grad.float()
                update = self._compute_update(self.state[p], p.shape, p.numel(), g_f, group)

                if p.dtype == torch.bfloat16:
                    p_f = p.float()
                    if wd != 0.0:
                        p_f.mul_(1.0 - lr * wd)
                    p_f.add_(update, alpha=-lr)
                    p.copy_(_stochastic_round_fp32_to_bf16(p_f))
                else:
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update.to(p.dtype), alpha=-lr)

        return loss
