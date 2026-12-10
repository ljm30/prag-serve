"""ReGrad (Retrievable Gradients), following the original implementation (oneal2000/ReGrad).

A meta-learner holds a LoRA init theta0 on the FFN of the second half of the layers and one
learned step size per LoRA tensor. Each passage is stored as the gradient of its language-modelling
loss at theta0. For a question, the retrieved gradients give one adapter

    theta = theta0 - gamma * step * sum_i g_i

which is mounted like any other LoRA. Meta-training learns theta0 and the step sizes so that this
one virtual update helps answer questions about the passages (a second-order objective).
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import re
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from prag_serve.backends.hf import patch
from prag_serve.config import ReGrad
from prag_serve.devices import load
from prag_serve.lora import LoRA, init_lora, load_tensors, save_tensors
from prag_serve.prompt import TEMPLATE_KWARGS

CONCISE = ("Your answer should be concise, which means it must be a short phrase or a single word, "
           "and sentences are not allowed!")
SYSTEM = "You are a helpful AI assistant who is ready to answer user's question. \n" + CONCISE
# ReGrad + ICL: the retrieved passages are also in the prompt
SYSTEM_CONTEXT = ("####CONTEXT begin####\n{context}\n####CONTEXT end####\n"
                  "You are a helpful AI assistant who is ready to answer user's question according to the CONTEXT. \n"
                  + CONCISE)


def default_prompt(tokenizer, context: bool = False) -> str:
    """The original ReGrad prompt (system instruction, question, "Answer: ") in the model's own chat
    template. A meta-learner keeps the template it was trained with, as text with a {question} slot
    and, for ReGrad + ICL, a {context} slot."""
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_CONTEXT if context else SYSTEM},
         {"role": "user", "content": "{question}"}],
        tokenize=False, add_generation_prompt=True, **TEMPLATE_KWARGS,
    )
    return text + "Answer: "


def prompt_ids(tokenizer, template: str, question: str, passages: list[str] | None = None) -> list[int]:
    """Fill the template; passages go into its {context} slot, joined by newlines as in the original."""
    if passages and "{context}" not in template:
        raise ValueError("this meta-learner was trained without passages in the prompt")
    values = {"question": question, "context": "\n".join(passages or [])}
    text = re.sub(r"\{(question|context)\}", lambda m: values[m.group(1)], template)
    return tokenizer.encode(text, add_special_tokens=False)


@dataclass
class MetaLearner:
    init: LoRA  # theta0
    steps: dict[str, torch.Tensor]  # "<module>.A" / "<module>.B" -> scalar step size
    prompt: str  # question prompt used in training, with a {question} and optionally a {context} slot

    @property
    def uses_context(self) -> bool:
        """ReGrad + ICL: answers with the retrieved passages in the prompt."""
        return "{context}" in self.prompt

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        save_tensors(self.init, directory / "init.safetensors")
        torch.save({k: v.detach().cpu() for k, v in self.steps.items()}, directory / "steps.pt")
        (directory / "prompt.txt").write_text(self.prompt)

    @classmethod
    def load(cls, directory: Path) -> "MetaLearner":
        directory = Path(directory)
        return cls(load_tensors(directory / "init.safetensors"),
                   torch.load(directory / "steps.pt", weights_only=True),
                   (directory / "prompt.txt").read_text())

    def adapter(self, grads: list[LoRA], gamma: float = 1.0) -> LoRA:
        """theta0 - gamma * step * sum of the retrieved gradients, as one LoRA."""
        A = {n: a - gamma * self.steps[f"{n}.A"] * sum(g.A[n] for g in grads) for n, a in self.init.A.items()}
        B = {n: b - gamma * self.steps[f"{n}.B"] * sum(g.B[n] for g in grads) for n, b in self.init.B.items()}
        return LoRA(A, B, self.init.alpha)


def _layer(name: str) -> int:
    return int(re.search(r"layers\.(\d+)\.", name).group(1))


class _Model:
    """Frozen bf16 base model (layers spread over the GPUs) with LoRA terms on the target modules of
    the second half of the layers."""

    def __init__(self, model: str, dtype: str, init: tuple[int, float, int] | None = None):
        """init: (rank, alpha, seed) to also create a fresh LoRA init for the target modules."""
        self.tokenizer, self.net = load(model, getattr(torch, dtype))
        self.dtype = getattr(torch, dtype)
        for p in self.net.parameters():
            p.requires_grad_(False)
        n = self.net.config.num_hidden_layers
        fresh = init_lora(self.net, *init) if init else None  # before patching renames the Linears
        self.layers = patch(self.net)
        self.targets = [name for name in self.layers if _layer(name) >= n // 2]
        if fresh:
            self.init = LoRA({k: fresh.A[k] for k in self.targets}, {k: fresh.B[k] for k in self.targets},
                             fresh.alpha)

    def place(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Each module's tensor on the device of that module."""
        return {n: t.to(self.layers[n].base.weight.device) for n, t in tensors.items()}

    def set(self, A: dict, B: dict, scale: float) -> None:
        for name in self.targets:
            self.layers[name].terms = [(A[name], B[name], scale)]

    def lm_loss(self, ids: list[int], labels: list[int] | None = None):
        ids_t = torch.tensor([ids], device=self.net.device)
        labels_t = ids_t if labels is None else torch.tensor([labels], device=self.net.device)
        with torch.autocast("cuda", dtype=self.dtype):
            return self.net(input_ids=ids_t, labels=labels_t).loss


def gradient(model: _Model, learner: MetaLearner, text: str, max_length: int) -> LoRA:
    """Language-modelling gradient of one passage at theta0 (an entry of the gradient bank)."""
    A = {n: t.requires_grad_() for n, t in model.place(learner.init.A).items()}
    B = {n: t.requires_grad_() for n, t in model.place(learner.init.B).items()}
    model.set(A, B, learner.init.scale)
    loss = model.lm_loss(model.tokenizer.encode(text)[:max_length])
    grads = torch.autograd.grad(loss, [*A.values(), *B.values()])
    k = len(A)
    return LoRA({n: g.cpu() for n, g in zip(A, grads[:k])}, {n: g.cpu() for n, g in zip(B, grads[k:])},
                learner.init.alpha)


def bank(model: str, learner: MetaLearner, jobs, cfg: ReGrad):
    """Gradient-bank entries for jobs (output path, passage), saved to the paths.
    Yields per-passage seconds."""
    m = _Model(model, cfg.dtype)
    for path, text in jobs:
        start = time.perf_counter()
        save_tensors(gradient(m, learner, text, cfg.gradient_max_length), Path(path))
        yield time.perf_counter() - start


def train_meta(model: str, tasks: list[dict], out: Path, cfg: ReGrad, prompt: str | None = None) -> MetaLearner:
    """Meta-training as in the original Meta.py (alpha_mode "tie", 10% warmup then linear decay).

    tasks: {"passages": [...], "question", "answer"}. The inner loss is the LM loss on each
    "Passage i: <text>"; the outer loss is the answer loss under theta0 - step * sum of gradients,
    with the question prompt (no passages). Progress goes to out/train_log.jsonl; every
    `cfg.save_every` steps the state goes to out/checkpoint.pt, and a rerun resumes from it.
    """
    torch.manual_seed(cfg.seed)
    m = _Model(model, cfg.dtype, (cfg.rank, cfg.alpha, cfg.seed))
    tok = m.tokenizer
    prompt = prompt or default_prompt(tok, cfg.context)
    if cfg.context != ("{context}" in prompt):
        raise ValueError(f"the prompt must {'' if cfg.context else 'not '}have a {{context}} slot")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "train_log.jsonl", "a")

    A = {n: torch.nn.Parameter(t) for n, t in m.place(m.init.A).items()}
    B = {n: torch.nn.Parameter(t) for n, t in m.place(m.init.B).items()}
    steps = {f"{n}.{k}": torch.nn.Parameter(torch.tensor(cfg.init_step, device=P[n].device))
             for n in m.targets for k, P in (("A", A), ("B", B))}
    theta = [*A.values(), *B.values()]
    params = theta + list(steps.values())
    scale = cfg.alpha / cfg.rank

    tasks = list(tasks)
    total = (len(tasks) + cfg.batch_size - 1) // cfg.batch_size * cfg.epochs
    if cfg.max_steps:
        total = min(total, cfg.max_steps)
    warmup = int(total * 0.1)
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, 0.01, 1.0, total_iters=max(warmup, 1)),
        torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, total_iters=total - warmup),
    ], milestones=[warmup])

    def task_loss(task):
        m.set(A, B, scale)
        gsum = None
        for i, passage in enumerate(task["passages"]):
            ids = tok.encode(f"Passage {i}: {passage}")[: cfg.max_context]
            with sdpa_kernel(SDPBackend.MATH):  # double backward needs the math kernel
                loss = m.lm_loss(ids)
                g = torch.autograd.grad(loss, theta, create_graph=True)
            gsum = g if gsum is None else [a + b for a, b in zip(gsum, g)]
        k = len(A)
        A2 = {n: A[n] - steps[f"{n}.A"] * gsum[j] for j, n in enumerate(A)}
        B2 = {n: B[n] - steps[f"{n}.B"] * gsum[k + j] for j, n in enumerate(B)}
        m.set(A2, B2, scale)
        p = prompt_ids(tok, prompt, task["question"], task["passages"] if cfg.context else None)
        a = tok.encode(task["answer"] + "\n", add_special_tokens=False)
        return m.lm_loss(p + a, [-100] * len(p) + a)

    ckpt = out / "checkpoint.pt"
    step, elapsed, running = 0, 0.0, 0.0
    if ckpt.exists():  # resume after an interruption
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for live, saved in ((A, state["A"]), (B, state["B"]), (steps, state["steps"])):
                for n, p in live.items():
                    p.copy_(saved[n])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        step, elapsed = state["step"], state["elapsed_s"]
        print(f"resumed from {ckpt} at step {step}", flush=True)

    def save_checkpoint():
        state = {"A": A, "B": B, "steps": steps, "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "step": step, "elapsed_s": elapsed + time.perf_counter() - start}
        torch.save(state, ckpt.with_suffix(".tmp"))
        ckpt.with_suffix(".tmp").replace(ckpt)  # atomic: a kill mid-save keeps the previous one

    # batch j of epoch e; each epoch has its own seeded order, so a resumed run sees the same batches
    batches = [(e, i) for e in range(cfg.epochs) for i in range(0, len(tasks), cfg.batch_size)][:total]
    order, order_epoch = None, None
    m.net.train()
    start = time.perf_counter()
    every = 100 if total > 200 else 1
    for e, i in batches[step:]:
        if e != order_epoch:
            order, order_epoch = list(tasks), e
            random.Random(cfg.seed + e).shuffle(order)
        batch = order[i : i + cfg.batch_size]
        for task in batch:
            loss = task_loss(task) / len(batch)
            loss.backward()
            running += loss.item()
        torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        if step % every == 0:
            line = json.dumps({"step": step, "total": total, "loss": running / every, "lr": sched.get_last_lr()[0],
                               "elapsed_s": elapsed + time.perf_counter() - start})
            print(line, flush=True)
            log_file.write(line + "\n")
            log_file.flush()
            running = 0.0
        if cfg.save_every and step % cfg.save_every == 0 and step < total:
            save_checkpoint()
    log_file.close()
    learner = MetaLearner(LoRA({n: p.detach().cpu() for n, p in A.items()},
                               {n: p.detach().cpu() for n, p in B.items()}, cfg.alpha),
                          {k: v.detach().cpu() for k, v in steps.items()}, prompt)
    learner.save(out)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))  # settings it was trained with
    ckpt.unlink(missing_ok=True)
    return learner
