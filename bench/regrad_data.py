"""ReGrad meta-training tasks from the authors' retrieval results (data_aug/<dataset>/train.json for
2WikiMultiHopQA, HotpotQA, ComplexWebQuestions, PopQA): {"passages", "question", "answer"} JSONL."""

import argparse
import json
from pathlib import Path

DATASETS = ["2wikimultihopqa", "complexwebquestions", "popqa", "hotpotqa"]  # order of the original mix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory with <dataset>/train.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    n = 0
    with open(args.out, "w") as f:
        for name in DATASETS:
            for d in json.load(open(Path(args.src) / name / "train.json")):
                answer = d["answer"][0] if isinstance(d["answer"], list) else d["answer"]
                answer = answer or ""  # 21 CWQ rows have no answer; the original trains them on "" too
                f.write(json.dumps({"passages": d["passages"], "question": d["question"], "answer": answer}) + "\n")
                n += 1
    print(n, "tasks")


if __name__ == "__main__":
    main()
