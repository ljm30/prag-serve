"""OSD Task LoRA data: the authors' 1500 open-domain QA task samples (doc_aug/kit.json in the
OSD release), converted to {"question", "answer"} JSONL for `prag train-task`."""

import argparse
import json
from pathlib import Path
import tarfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="OSD doc_aug.tar.gz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with tarfile.open(args.src) as tar:
        entries = json.load(tar.extractfile("doc_aug/kit.json"))
    rows = [{"question": d["input"], "answer": d["output"]}
            for e in entries for t in e["task"] if t["type"] == "open_domain_qa" for d in t["data"]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "task samples")


if __name__ == "__main__":
    main()
