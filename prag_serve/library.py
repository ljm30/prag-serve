"""Document library: passages, per-passage LoRAs, BM25 index, and question answering."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

from prag_serve import prompt
from prag_serve.lora import LoRA, load_tensors
from prag_serve.retrieve import BM25


@dataclass
class Answer:
    text: str
    doc_ids: list[str]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class Library:
    """Layout: library.json, docs.jsonl, augment.jsonl, loras/<row>.safetensors, index/; OSD
    libraries add task.safetensors, ReGrad libraries regrad/ (meta-learner; loras/ hold gradients)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "library.json").read_text())
        self.docs = [d for d in read_jsonl(self.path / "docs.jsonl") if d.get("trained")]
        self.by_id = {d["id"]: d for d in self.docs}
        self.index = BM25.load(self.path / "index")
        self.lora = lru_cache(maxsize=4096)(self._load_lora)
        self.method = self.meta["method"]
        self.task = load_tensors(self.path / "task.safetensors") if self.method == "osd" else None
        self.learner = None
        if self.method == "regrad":
            from prag_serve.regrad import MetaLearner

            self.learner = MetaLearner.load(self.path / "regrad")
        generation = self.meta["generation"]
        self.max_new_tokens = generation["max_new_tokens"]
        self.stop = tuple(generation["stop"])  # method's stop strings (ReGrad answers end with a newline)

    def _load_lora(self, doc_id: str) -> LoRA:
        row = self.by_id[doc_id]["row"]
        return load_tensors(self.path / "loras" / f"{row}.safetensors")

    def loras(self, doc_ids: list[str]) -> list[tuple[LoRA, float]]:
        """LoRAs to mount, as in the original implementations: PRAG sums document LoRAs with
        weight 1; OSD mounts the task LoRA plus the document LoRAs averaged (weight 1/k); ReGrad
        mounts one adapter computed from the retrieved gradients."""
        if self.learner is not None:
            gamma = self.meta["settings"]["regrad"]["gamma"]
            return [(self.learner.adapter([self.lora(i) for i in doc_ids], gamma), 1.0)]
        if self.task is None:
            return [(self.lora(i), 1.0) for i in doc_ids]
        return [(self.task, 1.0)] + [(self.lora(i), 1 / len(doc_ids)) for i in doc_ids]

    def retrieve(self, question: str, k: int) -> list[str]:
        return [self.docs[i]["id"] for i in self.index.search(question, k)]

    @property
    def default_mode(self) -> str:
        """"prag" (parameters only), or "combine" for a ReGrad + ICL library, which is trained for it."""
        return "combine" if self.learner is not None and self.learner.uses_context else "prag"

    def prompt_ids(self, tokenizer, question, doc_ids, mode) -> list[int]:
        """mode "prag": the question only; "combine": the passages are in the prompt too."""
        passages = [self.by_id[i]["text"] for i in doc_ids] if mode == "combine" else None
        if self.method == "regrad":
            from prag_serve import regrad

            return regrad.prompt_ids(tokenizer, self.learner.prompt, question, passages)
        return prompt.build(tokenizer, question, passages, fewshot=self.meta["fewshot"])

    def ask(self, backend, question, *, k=3, mode=None, max_new_tokens=None) -> Answer:
        mode = mode or self.default_mode
        if self.method == "regrad" and mode != self.default_mode:
            raise ValueError(f"this ReGrad library's meta-learner is trained for mode '{self.default_mode}'")
        doc_ids = self.retrieve(question, k)
        ids = self.prompt_ids(backend.tokenizer, question, doc_ids, mode)
        text = backend.generate(ids, self.loras(doc_ids), max_new_tokens or self.max_new_tokens, self.stop)
        return Answer(text, doc_ids)
