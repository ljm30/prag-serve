"""LoRA tensors, PEFT-compatible storage, and rank-concatenation merge."""

from dataclasses import dataclass
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

TARGETS = ("gate_proj", "up_proj", "down_proj")
_PREFIX = "base_model.model."


@dataclass
class LoRA:
    A: dict[str, torch.Tensor]  # module name -> (r, in_features)
    B: dict[str, torch.Tensor]  # module name -> (out_features, r)
    alpha: float

    @property
    def rank(self) -> int:
        return next(iter(self.A.values())).shape[0]

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


def save_tensors(lora: LoRA, path: Path) -> None:
    tensors = {}
    for name in lora.A:
        tensors[f"{_PREFIX}{name}.lora_A.weight"] = lora.A[name].contiguous()
        tensors[f"{_PREFIX}{name}.lora_B.weight"] = lora.B[name].contiguous()
    save_file(tensors, str(path), metadata={"lora_alpha": str(lora.alpha)})


def load_tensors(path: Path, alpha: float | None = None) -> LoRA:
    """alpha defaults to the value stored in the file's metadata."""
    if alpha is None:
        with safe_open(str(path), "pt") as f:
            alpha = float(f.metadata()["lora_alpha"])
    A, B = {}, {}
    for key, value in load_file(str(path)).items():
        name, kind = key.removeprefix(_PREFIX).rsplit(".lora_", 1)
        (A if kind == "A.weight" else B)[name] = value
    return LoRA(A, B, alpha)


def save_peft(lora: LoRA, directory: Path, base_model: str) -> None:
    """Write a standard PEFT adapter directory (readable by PEFT, vLLM, SGLang)."""
    directory.mkdir(parents=True, exist_ok=True)
    save_tensors(lora, directory / "adapter_model.safetensors")
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": lora.rank,
        "lora_alpha": lora.alpha,
        "lora_dropout": 0.0,
        "target_modules": sorted({n.rsplit(".", 1)[1] for n in lora.A}),
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "inference_mode": True,
    }
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2))


def concat(loras: list[tuple[LoRA, float]]) -> LoRA:
    """Merge sum_i w_i * s_i * B_i A_i into one LoRA by stacking along rank.

    Each term's weight and scale are folded into B, and alpha is set to the
    total rank so the merged adapter's own scale is 1.
    """
    names = loras[0][0].A
    A = {n: torch.cat([l.A[n] for l, _ in loras], dim=0) for n in names}
    B = {n: torch.cat([w * l.scale * l.B[n] for l, w in loras], dim=1) for n in names}
    rank = sum(l.rank for l, _ in loras)
    return LoRA(A, B, float(rank))


@torch.no_grad()
def merge_into(model: torch.nn.Module, lora: LoRA) -> None:
    """Add s * B A to the base weights of the target Linear layers (before any patching)."""
    for name, module in model.named_modules():
        if name in lora.A:
            w = module.weight
            w += (lora.scale * lora.B[name] @ lora.A[name]).to(w.device, w.dtype)


def init_lora(model: torch.nn.Module, rank: int, alpha: float, seed: int = 42) -> LoRA:
    """PEFT-style initialisation: A ~ kaiming_uniform(a=sqrt(5)), B = 0."""
    generator = torch.Generator().manual_seed(seed)
    A, B = {}, {}
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] in TARGETS and isinstance(module, torch.nn.Linear):
            a = torch.empty(rank, module.in_features)
            bound = (6 / ((1 + 5) * module.in_features)) ** 0.5  # kaiming_uniform, a=sqrt(5)
            a.uniform_(-bound, bound, generator=generator)
            A[name] = a
            B[name] = torch.zeros(module.out_features, rank)
    if not A:
        raise ValueError(f"no {'/'.join(TARGETS)} Linear layers: model architecture not supported")
    return LoRA(A, B, float(alpha))
