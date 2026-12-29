"""Weight quantization helpers.

* :func:`dynamic_int8` makes a real int8 model for faster CPU inference.
* :func:`fake_quantize` rounds weights to ``bits`` and back, to measure the quality cost
  (BPB) of int8/int4 before building optimized kernels.
"""

from __future__ import annotations

import copy
import warnings

import torch
from torch import nn


def dynamic_int8(model: nn.Module) -> nn.Module:
    """CPU-only: int8 weights for every ``nn.Linear``, activations stay float.

    Uses ``torch.ao.quantization``, which PyTorch is deprecating in favour of ``torchao``;
    switch to ``torchao`` when it is removed.
    """
    model = copy.deepcopy(model).float().cpu().eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


@torch.no_grad()
def fake_quantize(model: nn.Module, bits: int = 8) -> nn.Module:
    """Symmetric per-output-channel quantize-dequantize of all ``nn.Linear`` weights (in place)."""
    qmax = 2 ** (bits - 1) - 1
    for module in model.modules():
        if isinstance(module, nn.Linear):
            w = module.weight
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
            w.copy_((w / scale).round().clamp(-qmax - 1, qmax) * scale)
    return model


def _packed_tensors(model: nn.Module):
    """Yield packed weight/bias tensors from dynamically quantized layers."""
    for module in model.modules():
        if hasattr(module, "_packed_params") and callable(getattr(module, "weight", None)):
            yield module.weight()
            bias = module.bias() if callable(getattr(module, "bias", None)) else None
            if bias is not None:
                yield bias


def is_quantized(model: nn.Module) -> bool:
    """True if ``model`` contains dynamically quantized layers."""
    return any(True for _ in _packed_tensors(model))


def model_weight_bytes(model: nn.Module) -> int:
    """Actual weight memory in bytes, including dynamically quantized layers."""
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    total += sum(t.numel() * t.element_size() for t in _packed_tensors(model))
    return total


def weight_bytes(model: nn.Module, bits: int) -> int:
    """Approximate weight memory if all parameters were stored with ``bits`` bits."""
    numel = sum(p.numel() for p in model.parameters())
    numel += sum(t.numel() for t in _packed_tensors(model))
    return numel * bits // 8
