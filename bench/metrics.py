"""Answer extraction and F1, as in the original implementations."""

from collections import Counter
import re
import string


def normalize(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def extract(text, cot):
    if cot and "the answer is" in text:
        text = text[text.find("the answer is") + len("the answer is") :]
    text = text.strip()
    for stop in [".", "\n", ","]:
        pos = text.find(stop)
        if pos != -1:
            text = text[:pos].strip()
    return text


def answer_of(text, meta):
    """Short answer from a generation: ReGrad answers on the first line (its original extraction);
    PRAG-style methods use PRAG's extraction."""
    if meta["method"] == "regrad":
        return text.split("\n")[0].strip()
    return extract(text, meta["fewshot"] is not None)


def f1(pred, golds):
    best = 0.0
    for gold in golds:
        p, g = normalize(pred), normalize(gold)
        if (p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer")) and p != g:
            continue
        common = sum((Counter(p.split()) & Counter(g.split())).values())
        if common:
            prec, rec = common / len(p.split()), common / len(g.split())
            best = max(best, 2 * prec * rec / (prec + rec))
    return best

