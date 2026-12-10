"""Method settings. Defaults follow the original papers and implementations; every field is also a
command-line flag (`--<group>-<field>`, e.g. `--doc-lr`, `--regrad-batch-size`). A library records the
settings it was built with in library.json."""

import argparse
from dataclasses import dataclass, field, fields
import json
from typing import get_args


def opt(default, help: str):
    return field(default=default, metadata={"help": help})


@dataclass
class Augment:
    """Training-data generation (PRAG section 3.2.1): one rewrite and QA pairs per passage."""
    model: str | None = opt(None, "model that generates the data; None: the base model itself (PRAG's self-augmentation)")
    temperature: float = opt(0.7, "sampling in effect in the original runs")
    top_k: int = 50
    top_p: float = 0.9
    max_tokens: int = 512
    tries: int = opt(5, "regenerate QA pairs that do not parse")
    seed: int = 42


@dataclass
class Doc:
    """Per-document LoRA training (PRAG, OSD)."""
    rank: int = 2
    alpha: float = 32.0
    lr: float = 3e-4
    epochs: int = 1
    max_length: int = opt(3000, "tokens per training sample")
    dtype: str = opt("float32", "training precision of the base model")
    seed: int = opt(42, "LoRA init shared by all documents")


@dataclass
class OSD:
    """Task LoRA (original encode_task.py) and the orthogonality loss on document LoRAs."""
    lambda_orth: float = opt(10.0, "weight of the document/task orthogonality loss")
    task_samples: int = opt(1500, "generated QA pairs that train the Task LoRA")
    task_rank: int = 2
    task_alpha: float = 32.0
    task_lr: float = 1e-4
    task_epochs: int = 1
    task_batch_size: int = 8
    task_dropout: float = 0.2
    task_max_length: int = 300
    task_dtype: str = opt("float32", "training precision of the base model")
    seed: int = 42


@dataclass
class ReGrad:
    """Meta-learner (original Meta.py, alpha_mode "tie"), gradient bank and adapter."""
    rank: int = 16
    alpha: float = 32.0
    init_step: float = opt(1e-2, "initial learned step size")
    lr: float = 4e-4
    batch_size: int = 16
    epochs: int = 1
    clip: float = 0.5
    top_k: int = opt(3, "passages retrieved per training question")
    max_context: int = opt(1536, "passage tokens for a gradient in meta-training")
    gradient_max_length: int = opt(2048, "passage tokens for a gradient-bank entry")
    gamma: float = opt(1.0, "scale of the retrieved gradients at inference")
    max_new_tokens: int = 20
    dtype: str = opt("bfloat16", "precision of the base model")
    context: bool = opt(False, "ReGrad + ICL: the retrieved passages are also in the question prompt, "
                               "in meta-training and when answering")
    seed: int = 42
    max_steps: int | None = opt(None, "stop meta-training early")
    save_every: int = opt(500, "meta-training steps between checkpoints; an interrupted run resumes from the last")


GROUPS = {"augment": Augment, "doc": Doc, "osd": OSD, "regrad": ReGrad}


def add_args(parser: argparse.ArgumentParser, *groups: str) -> None:
    for group in groups:
        cls = GROUPS[group]
        g = parser.add_argument_group(f"{group} settings", cls.__doc__)
        for f in fields(cls):
            kind = next((t for t in get_args(f.type) if t is not type(None)), f.type)  # X | None -> X
            how = {"action": argparse.BooleanOptionalAction} if kind is bool else {"type": kind}
            g.add_argument(f"--{group}-{f.name.replace('_', '-')}", dest=f"{group}_{f.name}", default=f.default,
                           help=f"{f.metadata.get('help', '')} (default: {f.default})".lstrip(), **how)


def from_args(args: argparse.Namespace, group: str):
    cls = GROUPS[group]
    return cls(**{f.name: getattr(args, f"{group}_{f.name}") for f in fields(cls)})


def parse_engine_args(pairs: list[str] | None) -> dict:
    """["key=value", ...] -> {key: value}; values are read as JSON when they parse (numbers, booleans)."""
    out = {}
    for pair in pairs or []:
        key, value = pair.split("=", 1)
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out
