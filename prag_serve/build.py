"""Build or extend a library: split -> augment -> (method setup) -> train -> index. Each stage is timed.

Methods and what the user provides besides passages:
  prag    nothing
  osd     nothing: the Task LoRA is trained on one extra generated QA pair per passage
  regrad  QA pairs with gold answers, to meta-train the gradient learner (passages are retrieved
          from the library for each question, as the original retrieves them)

Every stage runs one copy of a model over all selected GPUs.
"""

from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import platform
import random
import re
import shutil
import time

import torch

from prag_serve import __version__
from prag_serve.config import GROUPS, OSD, Augment, Doc, ReGrad
from prag_serve.devices import isolated
from prag_serve.library import read_jsonl
from prag_serve.lora import init_lora, load_tensors, save_tensors
from prag_serve.retrieve import BM25

PRAG_MAX_NEW_TOKENS = 128
# settings each method uses; library.json records them
METHOD_GROUPS = {"prag": ("augment", "doc"), "osd": ("augment", "doc", "osd"), "regrad": ("regrad",)}


def split(text: str, words: int) -> list[str]:
    """Pack sentences into passages of about `words` words."""
    passages, current, count = [], [], 0
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        n = len(sentence.split())
        if current and count + n > words:
            passages.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += n
    if current:
        passages.append(" ".join(current))
    return passages


def _augment(model, texts, n, cfg, engine_args):
    """In its own process: the vLLM engine's GPU memory is freed for training afterwards."""
    from prag_serve.augment import augment, vllm_generator

    return augment(texts, vllm_generator(model, cfg, engine_args), n, cfg.tries)


def hardware() -> dict:
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {"gpus": gpus, "cpu": platform.processor() or platform.machine(), "torch": torch.__version__}


def build(
    docs_path, out, model, *, method="prag", fewshot=None, no_split=False, passage_words=100,
    augment_file=None, qa=None, task_lora=None, meta_learner=None, augment: Augment = Augment(),
    doc: Doc = Doc(), osd: OSD = OSD(), regrad: ReGrad = ReGrad(), engine_args=None,
):
    """Build a library, or extend an existing one (which keeps the settings it was built with).

    `augment_file` reuses generated training data (JSONL with text, rewrite, qa); `task_lora` (OSD) and
    `meta_learner` (ReGrad) reuse an existing one instead of training it; `qa` is the ReGrad
    meta-training JSONL of {"question", "answer"}; `engine_args` go to the vLLM engine that augments."""
    out = Path(out)
    (out / "loras").mkdir(parents=True, exist_ok=True)
    meta_path = out / "library.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        given = {"augment": augment, "doc": doc, "osd": osd, "regrad": regrad}
        meta = {"base_model": model, "method": method, "fewshot": fewshot, "version": __version__,
                "settings": {g: asdict(given[g]) for g in METHOD_GROUPS[method]}}
    method = meta["method"]
    cfg = {g: GROUPS[g](**v) for g, v in meta["settings"].items()}
    timing = {}

    @contextmanager
    def timed(stage):
        start = time.perf_counter()
        yield
        timing[f"{stage}_s"] = time.perf_counter() - start

    # 1. split, skipping passages already in the library
    with timed("split"):
        docs = read_jsonl(out / "docs.jsonl")
        known = {d["text"] for d in docs}
        new = []
        for src in read_jsonl(Path(docs_path)):
            pieces = [src["text"]] if no_split else split(src["text"], passage_words)
            for j, text in enumerate(pieces):
                if text not in known:
                    known.add(text)
                    doc_id = src["id"] if len(pieces) == 1 else f"{src['id']}#{j}"
                    new.append({"id": doc_id, "row": len(docs) + len(new), "text": text})
        texts = [d["text"] for d in new]

    # 2. augment (or import existing augmentation keyed by passage text); ReGrad needs none
    with timed("augment"):
        if method == "regrad" or not texts:
            augs = [{} for _ in texts]
        elif augment_file:
            given = {r["text"]: r for r in read_jsonl(Path(augment_file))}
            augs = [given.get(x) for x in texts]
        else:
            n = 4 if method == "osd" else 3
            augs = isolated(_augment, cfg["augment"].model or model, texts, n, cfg["augment"], engine_args or {})
            for a in augs:
                if a and n == 4:  # OSD: three pairs for the document LoRA, the fourth for the Task LoRA
                    a["task_qa"] = a["qa"].pop()
        with open(out / "augment.jsonl", "a") as f:
            for d, a in zip(new, augs):
                if a:
                    f.write(json.dumps({"id": d["id"], "text": d["text"], **a}) + "\n")

    # 3. method setup, once per library: OSD Task LoRA / ReGrad meta-learner
    with timed("setup"):
        if method == "osd" and not (out / "task.safetensors").exists():
            if task_lora:
                shutil.copy(task_lora, out / "task.safetensors")
            else:
                from prag_serve.train import train_task

                qas = [a["task_qa"] for a in augs if a]
                qas = random.Random(cfg["osd"].seed).sample(qas, min(cfg["osd"].task_samples, len(qas)))
                save_tensors(train_task(model, qas, cfg["osd"]), out / "task.safetensors")
        if method == "regrad" and not (out / "regrad" / "config.json").exists():  # written last
            if meta_learner:
                shutil.copytree(meta_learner, out / "regrad", dirs_exist_ok=True)
            else:
                from prag_serve.regrad import train_meta

                all_texts = [d["text"] for d in docs] + texts
                index = BM25.build(all_texts)
                k = cfg["regrad"].top_k
                tasks = [{"passages": [all_texts[i] for i in index.search(r["question"], k)],
                          "question": r["question"], "answer": r["answer"]} for r in read_jsonl(Path(qa))]
                train_meta(model, tasks, out / "regrad", cfg["regrad"])

    # 4. one LoRA per passage (ReGrad: one gradient per passage)
    with timed("train"):
        path = {d["row"]: str(out / "loras" / f"{d['row']}.safetensors") for d in new}
        if method == "regrad":
            from prag_serve.regrad import MetaLearner, bank

            learner = MetaLearner.load(out / "regrad")
            meta["settings"]["regrad"]["context"] = learner.uses_context  # a reused learner decides
            jobs = [(path[d["row"]], d["text"]) for d in new]
            per_doc = list(bank(model, learner, jobs, cfg["regrad"])) if jobs else []
        else:  # PRAG / OSD: every document LoRA starts from the library's fixed init
            from prag_serve.train import train_all

            d_cfg = cfg["doc"]
            init_path = out / "init.safetensors"
            if init_path.exists():
                init = load_tensors(init_path)
            else:
                from transformers import AutoConfig, AutoModelForCausalLM

                with torch.device("meta"):
                    skeleton = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model))
                init = init_lora(skeleton, d_cfg.rank, d_cfg.alpha, d_cfg.seed)
                save_tensors(init, init_path)
            task, lambda_orth = None, 0.0
            if method == "osd":
                task, lambda_orth = load_tensors(out / "task.safetensors"), cfg["osd"].lambda_orth
            jobs = [(path[d["row"]], d["text"], a) for d, a in zip(new, augs) if a is not None]
            per_doc = list(train_all(jobs, model, init, d_cfg, meta["fewshot"], task, lambda_orth)) if jobs else []
        for d, a in zip(new, augs):
            d["trained"] = a is not None

    # 5. index all trained passages
    with timed("index"):
        docs += new
        with open(out / "docs.jsonl", "w") as f:
            f.writelines(json.dumps(d) + "\n" for d in docs)
        BM25.build([d["text"] for d in docs if d.get("trained")]).save(out / "index")

    meta["generation"] = ({"max_new_tokens": cfg["regrad"].max_new_tokens, "stop": ["\n"]} if method == "regrad"
                          else {"max_new_tokens": PRAG_MAX_NEW_TOKENS, "stop": []})
    meta_path.write_text(json.dumps(meta, indent=2))
    stats = {
        "new_passages": len(new),
        "augment_failed": sum(a is None for a in augs),
        "trained": len(per_doc),
        "train_per_doc_s_mean": sum(per_doc) / len(per_doc) if per_doc else None,
        **timing,
        "hardware": hardware(),
    }
    with open(out / "build_stats.jsonl", "a") as f:
        f.write(json.dumps(stats) + "\n")
    return stats
