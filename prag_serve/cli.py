import argparse
import json
import os
from pathlib import Path
import time

from prag_serve.config import add_args, from_args, parse_engine_args


def main(argv=None):
    parser = argparse.ArgumentParser(prog="prag")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--gpus", help="GPUs that together hold the model, e.g. 0,1 (default: all visible)")
    engine = argparse.ArgumentParser(add_help=False)
    engine.add_argument("--engine-arg", action="append", metavar="KEY=VALUE",
                        help="extra vLLM/SGLang engine argument, e.g. max_model_len=8192 (repeatable)")

    b = sub.add_parser("build", parents=[common, engine], help="build or extend a document library",
                       description="Settings of an existing library are kept; the engine arguments go to "
                                   "the vLLM engine that generates training data.")
    b.add_argument("--docs", required=True, help='JSONL with {"id", "text"} per line')
    b.add_argument("--out", required=True)
    b.add_argument("--model", required=True)
    b.add_argument("--method", choices=["prag", "osd", "regrad"], default="prag")
    b.add_argument("--qa", help='ReGrad: JSONL of {"question", "answer"} with gold answers for meta-training')
    b.add_argument("--task-lora", help="OSD: reuse this Task LoRA instead of training one")
    b.add_argument("--meta-learner", help="ReGrad: reuse this meta-learner directory instead of training one")
    b.add_argument("--augment-file", help="reuse generated training data (JSONL with text, rewrite, qa)")
    b.add_argument("--fewshot", help="few-shot JSON; enables the CoT prompt")
    b.add_argument("--no-split", action="store_true", help="input rows are already passages")
    b.add_argument("--passage-words", type=int, default=100, help="passage length when splitting")
    add_args(b, "augment", "doc", "osd", "regrad")

    t = sub.add_parser("train-task", parents=[common], help="train an OSD Task LoRA from QA pairs")
    t.add_argument("--data", required=True, help='JSONL with {"question", "answer"} per line')
    t.add_argument("--model", required=True)
    t.add_argument("--out", required=True, help="output .safetensors")
    add_args(t, "osd")

    m = sub.add_parser("train-meta", parents=[common], help="train a ReGrad meta-learner from given passages and QA pairs")
    m.add_argument("--data", required=True, help='JSONL with {"passages", "question", "answer"} per line')
    m.add_argument("--model", required=True)
    m.add_argument("--out", required=True, help="output directory")
    m.add_argument("--prompt-file", help="question prompt with a {question} slot (default: chat template)")
    add_args(m, "regrad")

    answering = argparse.ArgumentParser(add_help=False)
    answering.add_argument("--library", required=True)
    answering.add_argument("--engine", choices=["hf", "vllm", "sglang"], default="hf")
    answering.add_argument("--model", help="defaults to the library's base model")

    a = sub.add_parser("ask", parents=[common, engine, answering], help="answer questions with a library",
                       description="Without a question, reads questions line by line from the terminal "
                                   "(the engine starts once).")
    a.add_argument("question", nargs="?")
    a.add_argument("--k", type=int, default=3)
    a.add_argument("--mode", choices=["prag", "combine"],
                   help="prag: parameters only; combine: passages in the prompt too (default: the library's)")
    a.add_argument("--max-new-tokens", type=int, help="defaults to the library's setting")

    s = sub.add_parser("serve", parents=[common, engine, answering],
                       help="serve a library over HTTP (OpenAI-compatible chat completions and /ask)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.gpus is not None:  # before anything touches CUDA
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    from prag_serve.library import read_jsonl

    if args.command == "build":
        from prag_serve.build import build
        from prag_serve.prompt import load_fewshot

        stats = build(
            args.docs, args.out, args.model, method=args.method,
            fewshot=load_fewshot(args.fewshot) if args.fewshot else None, no_split=args.no_split,
            passage_words=args.passage_words, augment_file=args.augment_file, qa=args.qa,
            task_lora=args.task_lora, meta_learner=args.meta_learner,
            augment=from_args(args, "augment"), doc=from_args(args, "doc"), osd=from_args(args, "osd"),
            regrad=from_args(args, "regrad"), engine_args=parse_engine_args(args.engine_arg),
        )
        print(json.dumps(stats, indent=2))
    elif args.command == "train-task":
        from prag_serve.lora import save_tensors
        from prag_serve.train import train_task

        start = time.perf_counter()
        qas = read_jsonl(Path(args.data))
        save_tensors(train_task(args.model, qas, from_args(args, "osd")), Path(args.out))
        print(json.dumps({"samples": len(qas), "seconds": time.perf_counter() - start}))
    elif args.command == "train-meta":
        from prag_serve.regrad import train_meta

        prompt = Path(args.prompt_file).read_text() if args.prompt_file else None
        train_meta(args.model, read_jsonl(Path(args.data)), Path(args.out), from_args(args, "regrad"), prompt)
    else:
        from prag_serve import Library, load_backend

        lib = Library(args.library)
        backend = load_backend(args.engine, args.model or lib.meta["base_model"],
                               **parse_engine_args(args.engine_arg))
        if args.command == "serve":
            import uvicorn

            from prag_serve.server import create_app

            uvicorn.run(create_app(lib, backend, Path(args.library).resolve().name), host=args.host, port=args.port)
            return
        questions = [args.question] if args.question else _read_questions()
        for question in questions:
            answer = lib.ask(backend, question, k=args.k, mode=args.mode, max_new_tokens=args.max_new_tokens)
            print(answer.text.strip())
            print("docs:", ", ".join(answer.doc_ids), flush=True)


def _read_questions():
    """Questions typed (or piped) one per line, until an empty line or end of input."""
    while True:
        try:
            line = input("question> ").strip()
        except EOFError:
            return
        if not line:
            return
        yield line


if __name__ == "__main__":
    main()
