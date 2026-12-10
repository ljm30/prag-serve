"""Transformers reference backend: LoRA terms are added directly on the target Linear layers.
The model's layers are spread over the visible GPUs."""

from contextlib import contextmanager
import threading

import torch
import torch.nn.functional as F

from prag_serve.devices import load
from prag_serve.lora import TARGETS, LoRA


class LoRALinear(torch.nn.Module):
    """y = base(x) + sum_i s_i * B_i (A_i dropout(x)); dropout is only active in training."""

    def __init__(self, base: torch.nn.Linear):
        super().__init__()
        self.base = base
        self.terms: list[tuple[torch.Tensor, torch.Tensor, float]] = []
        self.dropout = 0.0

    def forward(self, x):
        y = self.base(x)
        if self.terms:
            x = F.dropout(x, self.dropout, self.training)
        for A, B, s in self.terms:
            y = y + s * F.linear(F.linear(x, A), B)
        return y


def patch(model: torch.nn.Module) -> dict[str, LoRALinear]:
    """Wrap every target Linear once; returns layers keyed by their original module name."""
    layers = {}
    for name, module in list(model.named_modules()):
        if name.rsplit(".", 1)[-1] in TARGETS and isinstance(module, torch.nn.Linear):
            parent, child = name.rsplit(".", 1)
            wrapped = LoRALinear(module)
            setattr(model.get_submodule(parent), child, wrapped)
            layers[name] = wrapped
    if not layers:
        raise ValueError(f"no {'/'.join(TARGETS)} Linear layers: model architecture not supported")
    return layers


class HFBackend:
    def __init__(self, model: str, dtype=torch.float32):
        self.tokenizer, self.model = load(model, dtype)
        self.model.eval()
        self.layers = patch(self.model)
        self._lock = threading.Lock()

    @classmethod
    def from_model(cls, model, tokenizer):
        self = cls.__new__(cls)
        self.model, self.tokenizer = model.eval(), tokenizer
        self.layers = patch(model)
        self._lock = threading.Lock()
        return self

    @contextmanager
    def attached(self, loras: list[tuple[LoRA, float]]):
        for name, layer in self.layers.items():
            p = layer.base.weight
            layer.terms = [
                (l.A[name].to(p.device, p.dtype), l.B[name].to(p.device, p.dtype), w * l.scale)
                for l, w in loras
                if name in l.A
            ]
        try:
            yield
        finally:
            for layer in self.layers.values():
                layer.terms = []

    @torch.no_grad()
    def generate(self, prompt_ids, loras, max_new_tokens=128, stop=()) -> str:
        ids = torch.tensor([prompt_ids], device=self.model.device)
        with self._lock, self.attached(loras):
            out = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id or 0,
                stop_strings=list(stop) or None,
                tokenizer=self.tokenizer,
            )
        text = self.tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True)
        for s in stop:  # like vLLM and SGLang, the stop string is not part of the output
            text = text.split(s)[0]
        return text
