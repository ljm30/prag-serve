"""Inference benchmark: engine x mode x top-k x concurrency on the HotpotQA set.

Each configuration answers all questions with `concurrency` client threads and records
per-request latency (LoRA preparation + generation), throughput, token counts, and F1. Output tokens
are counted by re-tokenizing the answer text (the stop string and EOS are not counted). Each
(mode, k) is warmed up first; adapters are reset between configurations so each starts with a cold
LoRA cache. Answers go to predictions.jsonl.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time

from bench.metrics import answer_of, f1
from prag_serve import Library, load_backend
from prag_serve.build import hardware


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def run_all(backend, jobs, concurrency, max_new_tokens, stop=()):
    """Answer jobs with `concurrency` client threads; returns (latency, text) per job."""

    def run(job):
        _, prompt, loras = job
        s = time.perf_counter()
        text = backend.generate(prompt, loras, max_new_tokens, stop)
        return time.perf_counter() - s, text

    with ThreadPoolExecutor(concurrency) as pool:
        return list(pool.map(run, jobs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--engine", default="vllm")
    ap.add_argument("--modes", default="prag,combine", help="prag, combine, closed (no LoRA, no context), rag (context only)")
    ap.add_argument("--ks", default="3,1")
    ap.add_argument("--concurrency", default="1,4,16,64")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lib = Library(args.library)
    t = time.perf_counter()
    backend = load_backend(args.engine, lib.meta["base_model"])
    startup = time.perf_counter() - t
    rows = [json.loads(l) for l in Path(args.questions).read_text().splitlines()][: args.limit]
    t = time.perf_counter()
    for r in rows:
        lib.retrieve(r["question"], 3)
    retrieve_ms = 1000 * (time.perf_counter() - t) / len(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {"engine": args.engine, "startup_s": startup, "retrieve_ms_per_query": retrieve_ms,
           "hardware": hardware()}
    (out / "env.json").write_text(json.dumps(env, indent=2))
    print(json.dumps(env))

    for mode in args.modes.split(","):
        for k in map(int, args.ks.split(",")):
            jobs = []
            for r in rows:
                ids = [i for i in r["doc_ids"] if i in lib.by_id][:k]
                if mode in ("closed", "rag"):  # baselines without LoRA: no context / context only
                    ids_ctx = ids if mode == "rag" else []
                    prompt = lib.prompt_ids(backend.tokenizer, r["question"], ids_ctx, "combine")
                    jobs.append((r, prompt, []))
                else:
                    prompt = lib.prompt_ids(backend.tokenizer, r["question"], ids, mode)
                    jobs.append((r, prompt, lib.loras(ids)))
            # warm up (engines may compile kernels on first use of a shape), not measured
            run_all(backend, jobs[:16], 16, lib.max_new_tokens, lib.stop)
            run_all(backend, jobs[:4], 1, lib.max_new_tokens, lib.stop)
            for c in map(int, args.concurrency.split(",")):
                if hasattr(backend, "reset"):
                    backend.reset()
                start = time.perf_counter()
                results = run_all(backend, jobs, c, lib.max_new_tokens, lib.stop)
                wall = time.perf_counter() - start
                lat = [x for x, _ in results]
                scores = [f1(answer_of(text, lib.meta), j[0]["answers"]) for j, (_, text) in zip(jobs, results)]
                n_in = [len(j[1]) for j in jobs]
                n_out = [len(backend.tokenizer.encode(text, add_special_tokens=False)) for _, text in results]
                row = {
                    "engine": args.engine, "mode": mode, "k": k, "concurrency": c, "n": len(jobs),
                    "f1": 100 * sum(scores) / len(jobs), "throughput_qps": len(jobs) / wall, "wall_s": wall,
                    "latency_p50_s": statistics.median(lat), "latency_p95_s": pct(lat, 0.95),
                    "prompt_tokens_mean": statistics.mean(n_in), "output_tokens_mean": statistics.mean(n_out),
                    "output_tokens_per_s": sum(n_out) / wall, "total_tokens_per_s": (sum(n_in) + sum(n_out)) / wall,
                }
                with open(out / "predictions.jsonl", "a") as f:
                    for j, (x, text), s, n in zip(jobs, results, scores, n_out):
                        f.write(json.dumps({"mode": mode, "k": k, "concurrency": c, "qid": j[0]["qid"],
                                            "latency_s": x, "output_tokens": n, "f1": s, "text": text}) + "\n")
                print(json.dumps(row), flush=True)
                with open(out / "results.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
    if hasattr(backend, "close"):
        backend.close()


if __name__ == "__main__":
    main()
