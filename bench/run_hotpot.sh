#!/usr/bin/env bash
# PRAG on HotpotQA 300 with the paper's setup (self-augmentation by the base model, CoT few-shot):
# data -> library (timed) -> inference grids, with closed-book and standard-RAG baselines.
# Usage: bench/run_hotpot.sh <run-name>
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f local/env.sh ] && source local/env.sh  # machine-specific paths, see bench/README.md
: "${PRAG_WORK:?}" "${PRAG_MODEL:?}"
RUN=$PRAG_WORK/runs/${1:?run name}
SRC=$PRAG_WORK/data/hotpot/prag-augmented300.json  # PRAG's HotpotQA 300 set
FEWSHOT=$PRAG_WORK/vendor/PRAG/src/fewshot/hotpotqa.json
mkdir -p "$RUN"
exec > >(tee -a "$RUN/log.txt") 2>&1
echo "host=$(hostname) start=$(date -Is) commit=$(cat .commit 2>/dev/null || echo unknown)"

[ -f "$RUN/data/questions.jsonl" ] || .venv/bin/python bench/hotpot.py --src "$SRC" --out "$RUN/data"
[ -f "$RUN/lib/library.json" ] || .venv/bin/prag build --docs "$RUN/data/docs.jsonl" --no-split --fewshot "$FEWSHOT" \
  --model "$PRAG_MODEL" --out "$RUN/lib"

A="--library $RUN/lib --questions $RUN/data/questions.jsonl --modes prag,combine,closed,rag --ks 3,1 --concurrency 1,4,16,64"
.venv/bin/python -m bench.infer $A --engine vllm --out "$RUN/infer-vllm" > "$RUN/infer-vllm.log" 2>&1
.venvs/sglang/bin/python -m bench.infer $A --engine sglang --out "$RUN/infer-sglang" > "$RUN/infer-sglang.log" 2>&1
echo "done=$(date -Is)"
