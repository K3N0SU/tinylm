
from __future__ import annotations

import torch
import torch.nn as nn

_WEIGHTS = {"Attention": ("wqkv", "wo"), "SwiGLU": ("w_gate_up", "w_down")}


def _dequant_property(name: str):
    def get(self):
        q = getattr(self, name + "_int8")
        scale = getattr(self, name + "_scale")
        return q.to(self.dequant_dtype) * scale.to(self.dequant_dtype)
    return property(get)


def quantize_int8(model: nn.Module, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    for block in model.blocks:
        for mod in (block.attn, block.mlp):
            names = _WEIGHTS[type(mod).__name__]
            for name in names:
                w = mod._parameters.pop(name).detach().float()
                scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
                mod.register_buffer(name + "_int8", q)
                mod.register_buffer(name + "_scale", scale)
            cls = type(mod)
            mod.__class__ = type(cls.__name__ + "Int8", (cls,),
                                 {n: _dequant_property(n) for n in names})
            mod.dequant_dtype = dtype
    return model


def weight_bytes(model: nn.Module) -> int:
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    for name, b in model.named_buffers():
        if "rope" not in name:
            total += b.numel() * b.element_size()
    return total
