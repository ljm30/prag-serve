#!/usr/bin/env bash
# ReGrad on HotpotQA 300 with a meta-learner trained by bench/run_meta.sh (authors' data, original
# prompt): gradient-bank library (timed) -> inference grids. Usage:
#   bench/run_regrad.sh <run-name> <prag-run-name> <meta-learner-dir>
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f local/env.sh ] && source local/env.sh  # machine-specific paths, see bench/README.md
: "${PRAG_WORK:?}" "${PRAG_MODEL:?}"
RUN=$PRAG_WORK/runs/${1:?run name}
PRAG=$PRAG_WORK/runs/${2:?prag run name}
LEARNER=${3:?meta-learner dir}
mkdir -p "$RUN"
exec > >(tee -a "$RUN/log.txt") 2>&1
echo "host=$(hostname) start=$(date -Is) commit=$(cat .commit 2>/dev/null || echo unknown) learner=$LEARNER"

[ -f "$RUN/lib/library.json" ] || .venv/bin/prag build --docs "$PRAG/data/docs.jsonl" --no-split \
  --model "$PRAG_MODEL" --method regrad --meta-learner "$LEARNER" --out "$RUN/lib"

MODE=prag  # ReGrad + ICL learners answer with the passages in the prompt
grep -q "{context}" "$LEARNER/prompt.txt" && MODE=combine
A="--library $RUN/lib --questions $PRAG/data/questions.jsonl --modes $MODE,closed --ks 3,1 --concurrency 1,4,16,64"
.venv/bin/python -m bench.infer $A --engine vllm --out "$RUN/infer-vllm" > "$RUN/infer-vllm.log" 2>&1
.venvs/sglang/bin/python -m bench.infer $A --engine sglang --out "$RUN/infer-sglang" > "$RUN/infer-sglang.log" 2>&1
echo "done=$(date -Is)"
