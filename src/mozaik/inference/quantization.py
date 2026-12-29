"""Weight quantization helpers.

* :func:`dynamic_int8` makes a real int8 model for faster CPU inference.
* :func:`quantize_int4` replaces every ``nn.Linear`` with :class:`Int4Linear`, packing two
  4-bit weights per byte for real memory savings on CPU and GPU.
* :func:`fake_quantize` rounds weights to ``bits`` and back, to measure the quality cost
  (BPB) of int8/int4 without changing layer types.
"""

from __future__ import annotations

import copy
import warnings

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Int4Linear(nn.Module):
    """Symmetric per-output-channel 4-bit weight-only linear layer (2 weights per uint8 byte)."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
        q = (w / scale).round().clamp(-8, 7).to(torch.int16) + 8  # unsigned 0..15
        if self.in_features % 2:
            q = F.pad(q, (0, 1), value=8)
        packed = (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8)
        self.register_buffer("qweight", packed.contiguous())
        self.register_buffer("scale", scale.to(torch.float16).contiguous())
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    def dequantize(self, dtype: torch.dtype) -> Tensor:
        low = (self.qweight & 0x0F).to(torch.int8) - 8
        high = ((self.qweight >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack((low, high), dim=-1).reshape(self.out_features, -1)
        if unpacked.shape[1] != self.in_features:
            unpacked = unpacked[:, : self.in_features]
        return unpacked.to(dtype) * self.scale.to(dtype)

    def forward(self, x: Tensor) -> Tensor:
        w = self.dequantize(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, w, bias)


def quantize_int4(model: nn.Module) -> nn.Module:
    """Return a copy of ``model`` with every ``nn.Linear`` replaced by :class:`Int4Linear`."""
    model = copy.deepcopy(model).eval()

    def _replace(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, name, Int4Linear(child))
            else:
                _replace(child)

    _replace(model)
    return model


def dynamic_int8(model: nn.Module) -> nn.Module:
    """CPU-only: int8 weights for every ``nn.Linear``, activations stay float.

    Prefers ``torchao`` when installed, falling back to ``torch.ao.quantization``.
    """
    model = copy.deepcopy(model).float().cpu().eval()
    try:
        from torchao.quantization import int8_dynamic_activation_int8_weight, quantize_

        quantize_(model, int8_dynamic_activation_int8_weight())
        return model
    except ImportError:
        pass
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
    """Yield packed weight/bias tensors from dynamically quantized int8 layers."""
    for module in model.modules():
        if hasattr(module, "_packed_params") and callable(getattr(module, "weight", None)):
            yield module.weight()
            bias = module.bias() if callable(getattr(module, "bias", None)) else None
            if bias is not None:
                yield bias


def _int4_modules(model: nn.Module) -> list[Int4Linear]:
    return [m for m in model.modules() if isinstance(m, Int4Linear)]


def is_quantized(model: nn.Module) -> bool:
    """True if ``model`` contains quantized int8 or int4 layers."""
    return bool(_int4_modules(model)) or any(True for _ in _packed_tensors(model))


def model_precision_name(model: nn.Module) -> str:
    """Human-readable precision name: ``int4``, ``int8``, ``bfloat16``, ``float16``, ``float32``."""
    if _int4_modules(model):
        return "int4"
    if any(True for _ in _packed_tensors(model)):
        return "int8"
    first = next(model.parameters(), None)
    return str(first.dtype).replace("torch.", "") if first is not None else "float32"


def model_weight_bytes(model: nn.Module) -> int:
    """Actual weight memory in bytes, including packed int8 and int4 layers."""
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    total += sum(t.numel() * t.element_size() for t in _packed_tensors(model))
    for m in _int4_modules(model):
        total += m.qweight.numel() * m.qweight.element_size()
        total += m.scale.numel() * m.scale.element_size()
    return total


def weight_bytes(model: nn.Module, bits: int) -> int:
    """Approximate weight memory if all parameters were stored with ``bits`` bits."""
    numel = sum(p.numel() for p in model.parameters())
    numel += sum(t.numel() for t in _packed_tensors(model))
    numel += sum(m.in_features * m.out_features for m in _int4_modules(model))
    return numel * bits // 8
