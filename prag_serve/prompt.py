"""PRAG prompt templates (from the original implementation)."""

import json
from pathlib import Path

USER = (
    "You should answer the question by referring to the knowledge provided below "
    "and integrating your own knowledge.\n{passages}\n\nQuestion: {question}"
)
USER_COT = (
    "You should reference the knowledge provided below and combine it with your own "
    "knowledge to answer the question. Please follow the format of the example I "
    "provided above.\nHere are some examples about how to answer the questions.\n"
    "{fewshot}Here are some reference.\n{passages}\n\n"
    "Let's think step by step. Answer the questions in the same format as above.\n"
    "Question: {question}"
)
ASSISTANT = "The answer is {answer}"
ASSISTANT_COT = "Answer: {answer}"

# Llama 3 templates insert today's date; pin it so prompts do not change over time.
TEMPLATE_KWARGS = {"date_string": "26 Jul 2024"}


def load_fewshot(path: str | Path) -> str:
    rows = json.loads(Path(path).read_text())
    return "".join(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in rows)


def chat_ids(tokenizer, user: str) -> list[int]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        **TEMPLATE_KWARGS,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def build(tokenizer, question, passages=None, answer=None, fewshot=None) -> list[int]:
    question = question.strip()
    if not question.endswith("?"):
        question += "?"
    elif question.endswith(" ?"):
        question = question[:-1].strip() + "?"
    if answer is None:
        answer = ""
    else:
        answer = answer.strip()
        if not answer.endswith("."):
            answer += "."
    context = "".join(f"Passage {i + 1}: {p}\n" for i, p in enumerate(passages or []))
    if fewshot is None:
        user = USER.format(question=question, passages=context)
        assistant = ASSISTANT.format(answer=answer)
    else:
        user = USER_COT.format(question=question, passages=context, fewshot=fewshot)
        assistant = ASSISTANT_COT.format(answer=answer)
    return chat_ids(tokenizer, user) + tokenizer.encode(assistant, add_special_tokens=False)
