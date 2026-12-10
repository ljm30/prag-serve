"""Convert the PRAG HotpotQA 300 set into prag-serve inputs: docs.jsonl (unique passages) and
questions.jsonl (question, answers, the three passage ids used by the original setup)."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="prag-augmented300.json")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rows = json.loads(Path(args.src).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids, docs, questions = {}, [], []
    for row in rows:
        doc_ids = []
        for a in row["augment"]:
            text = a["passage"]
            if text not in ids:
                ids[text] = f"p{len(ids)}"
                docs.append({"id": ids[text], "text": text})
            doc_ids.append(ids[text])
        answers = row["answer"] if isinstance(row["answer"], list) else [row["answer"]]
        questions.append({"qid": row["qid"], "question": row["question"], "answers": answers,
                          "doc_ids": doc_ids})
    for name, data in [("docs", docs), ("questions", questions)]:
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in data)
    print(f"{len(questions)} questions, {len(docs)} unique passages")


if __name__ == "__main__":
    main()
