"""Data augmentation: one rewrite and n QA pairs per passage (PRAG: 3; OSD: 4, the fourth is
task-LoRA data)."""

import json
from typing import Callable

from prag_serve.config import Augment

REWRITE = (
    "Rewrite the following passage. While keeping the entities, proper nouns, and key "
    "details such as names, locations, and terminology intact, create a new version of "
    "the text that expresses the same ideas in a different way. Make sure the revised "
    "passage is distinct from the original one, but preserves the core meaning and "
    "relevant information.\n{passage}"
)
QA = (
    "I will provide a passage of text, and you need to generate {n} different questions "
    "based on the content of this passage. Each question should be answerable using the "
    "information provided in the passage. Additionally, please provide an appropriate answer "
    "for each question derived from the passage.\n"
    "You need to generate the question and answer in the following format:\n"
    "[\n"
    "    {{\n"
    '        "question": "What is the capital of France?",\n'
    '        "answer": "Paris"\n'
    '        "full_answer": "The capital of France is Paris."\n'
    "    }}, \n"
    "]\n\n"
    "This list should have at least {n} elements. You only need to output this list in "
    "the above format.\n"
    "Passage:\n{passage}"
)
Generate = Callable[[list[str]], list[str]]  # user prompts -> completions


NUMBERS = {3: "three", 4: "four"}


def parse_qa(text: str, n: int = 3):
    text = text[text.find("[") :].strip()
    if text.endswith(","):
        text = text[:-1]
    if not text.endswith("]"):
        text += "]"
    try:
        qa = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(qa, list) or len(qa) < n:
        return None
    qa = qa[:n]
    for row in qa:
        if not isinstance(row, dict) or not {"question", "answer", "full_answer"} <= row.keys():
            return None
        if isinstance(row["answer"], list):
            row["answer"] = ", ".join(map(str, row["answer"]))
        elif row["answer"] is None:
            row["answer"] = "Unknown"
        else:
            row["answer"] = str(row["answer"])
    return qa


def augment(passages: list[str], generate: Generate, n: int = 3, tries: int = 5) -> list[dict | None]:
    """Returns {"rewrite", "qa"} per passage, or None when no valid QA was produced."""
    rewrites = generate([REWRITE.format(passage=p) for p in passages])
    qas = [None] * len(passages)
    todo = list(range(len(passages)))
    for _ in range(tries):
        if not todo:
            break
        outputs = generate([QA.format(passage=passages[i], n=NUMBERS[n]) for i in todo])
        for i, text in zip(todo, outputs):
            qas[i] = parse_qa(text, n)
        todo = [i for i in todo if qas[i] is None]
    return [None if q is None else {"rewrite": r, "qa": q} for r, q in zip(rewrites, qas)]


def vllm_generator(model: str, cfg: Augment, engine_args: dict) -> Generate:
    """One vLLM engine, tensor-parallel over the visible GPUs."""
    from vllm import LLM, SamplingParams

    from prag_serve.devices import gpu_count

    llm = LLM(model, seed=cfg.seed, **{"tensor_parallel_size": max(gpu_count(), 1), **engine_args})
    params = SamplingParams(temperature=cfg.temperature, top_k=cfg.top_k, top_p=cfg.top_p,
                            max_tokens=cfg.max_tokens)
    tokenizer = llm.get_tokenizer()

    def generate(prompts):
        from prag_serve.prompt import chat_ids

        inputs = [{"prompt_token_ids": chat_ids(tokenizer, p)} for p in prompts]
        return [o.outputs[0].text for o in llm.generate(inputs, params, use_tqdm=False)]

    return generate
