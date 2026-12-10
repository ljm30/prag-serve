"""LoRA training: per-document LoRAs (PRAG, OSD) and the OSD Task LoRA.

The model is wrapped once; parameters are reset to a fixed init for every LoRA."""

from pathlib import Path
import random
import time

import torch

from prag_serve import prompt
from prag_serve.backends.hf import patch
from prag_serve.config import OSD, Doc
from prag_serve.devices import load
from prag_serve.lora import LoRA, init_lora, merge_into, save_tensors


def samples(tokenizer, passage: str, aug: dict, fewshot: str | None, max_length: int) -> list[list[int]]:
    """PRAG training data: the first ceil(n/2) QA pairs with passage and rewrite as context, the rest without."""
    qas = aug["qa"]
    key = "answer" if fewshot is None else "full_answer"
    with_context = (len(qas) + 1) // 2
    out = []
    for i, qa in enumerate(qas):
        contexts = [[passage], [aug["rewrite"]]] if i < with_context else [None]
        for ctx in contexts:
            ids = prompt.build(tokenizer, qa["question"], ctx, qa[key], fewshot)
            out.append(ids[:max_length])
    return out


class Trainer:
    """Trains LoRAs on a fixed model, each starting from the same init.

    `ortho` (OSD): task LoRA A matrices; adds lambda * sum ||A_doc A_task^T||_F^2 to the loss so
    document LoRAs stay orthogonal to the task subspace.
    """

    def __init__(self, model, init: LoRA, lr: float = 3e-4, epochs: int = 1, *, dropout: float = 0.0,
                 ortho: dict[str, torch.Tensor] | None = None, lambda_orth: float = 0.0):
        self.model, self.init, self.lr, self.epochs = model, init, lr, epochs
        for p in model.parameters():
            p.requires_grad_(False)
        layers = patch(model)
        w = {n: layer.base.weight for n, layer in layers.items()}  # each LoRA lives with its layer
        self.A = {n: torch.nn.Parameter(init.A[n].to(w[n].device, w[n].dtype, copy=True)) for n in layers}
        self.B = {n: torch.nn.Parameter(init.B[n].to(w[n].device, w[n].dtype, copy=True)) for n in layers}
        for n, layer in layers.items():
            layer.terms = [(self.A[n], self.B[n], init.scale)]
            layer.dropout = dropout
        self.params = [*self.A.values(), *self.B.values()]
        self.ortho = {n: a.to(w[n].device, w[n].dtype) for n, a in ortho.items()} if ortho else None
        self.lambda_orth = lambda_orth

    def train(self, sequences: list[list[int]], labels: list[list[int]] | None = None,
              batch_size: int = 1) -> LoRA:
        """Labels default to the inputs (loss over the whole sequence, as in PRAG)."""
        with torch.no_grad():
            for n in self.A:
                self.A[n].copy_(self.init.A[n])
                self.B[n].copy_(self.init.B[n])
        optimizer = torch.optim.AdamW(self.params, lr=self.lr)
        device = self.model.device
        labels = labels or sequences
        self.model.train()
        for _ in range(self.epochs):
            for i in range(0, len(sequences), batch_size):
                ids, lab, mask = _pad(sequences[i : i + batch_size], labels[i : i + batch_size], device)
                loss = self.model(input_ids=ids, attention_mask=mask, labels=lab).loss
                if self.ortho:
                    loss = loss + self.lambda_orth * sum(  # terms live on their layers' GPUs
                        (self.A[n] @ t.T).pow(2).sum().to(loss.device) for n, t in self.ortho.items())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.model.eval()
        return LoRA(
            {n: p.detach().cpu().clone() for n, p in self.A.items()},
            {n: p.detach().cpu().clone() for n, p in self.B.items()},
            self.init.alpha,
        )


def _pad(seqs, labels, device):
    """Right-pad a batch; padded positions are masked out of attention and loss."""
    n = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (n - len(s)) for s in seqs], device=device)
    lab = torch.tensor([l + [-100] * (n - len(l)) for l in labels], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in seqs], device=device)
    return ids, lab, mask


def train_task(model: str, qas: list[dict], cfg: OSD) -> LoRA:
    """OSD Task LoRA: closed-book QA, loss on the answer only (as the original encode_task.py)."""
    tokenizer, net = load(model, getattr(torch, cfg.task_dtype))
    qas = list(qas)
    random.Random(cfg.seed).shuffle(qas)
    seqs, labels = [], []
    for qa in qas:
        p = prompt.build(tokenizer, qa["question"])
        a = tokenizer.encode(qa["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
        seqs.append((p + a)[: cfg.task_max_length])
        labels.append(([-100] * len(p) + a)[: cfg.task_max_length])
    init = init_lora(net, cfg.task_rank, cfg.task_alpha, cfg.seed)
    trainer = Trainer(net, init, cfg.task_lr, cfg.task_epochs, dropout=cfg.task_dropout)
    return trainer.train(seqs, labels, cfg.task_batch_size)


def train_all(jobs, model: str, init: LoRA, cfg: Doc, fewshot: str | None = None, task: LoRA | None = None,
              lambda_orth: float = 0.0):
    """jobs: (output path, passage, augmentation); one LoRA per job, saved to its path.
    With `task` (OSD), documents are trained on base + task LoRA with the orthogonality loss.

    Yields per-document training seconds.
    """
    tokenizer, net = load(model, getattr(torch, cfg.dtype))
    if task is not None:
        merge_into(net, task)
    trainer = Trainer(net, init, cfg.lr, cfg.epochs, ortho=task.A if task else None, lambda_orth=lambda_orth)
    for path, passage, aug in jobs:
        start = time.perf_counter()
        save_tensors(trainer.train(samples(tokenizer, passage, aug, fewshot, cfg.max_length)), Path(path))
        yield time.perf_counter() - start
