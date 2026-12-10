#!/usr/bin/env bash
# ReGrad meta-training on the authors' mixed training data (bench/regrad_data.py) with the original
# Llama-3 prompt; with --regrad-context, ReGrad + ICL (passages in the prompt). Usage:
#   bench/run_meta.sh <run-name> [extra train-meta args]
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f local/env.sh ] && source local/env.sh  # machine-specific paths, see bench/README.md
: "${PRAG_WORK:?}" "${PRAG_MODEL:?}"
RUN=$PRAG_WORK/runs/${1:?run name}
mkdir -p "$RUN"
exec > >(tee -a "$RUN/log.txt") 2>&1
PROMPT=bench/regrad_prompt_llama3.txt
[[ " ${*:2} " == *" --regrad-context "* ]] && PROMPT=bench/regrad_prompt_llama3_context.txt
echo "host=$(hostname) start=$(date -Is) commit=$(cat .commit 2>/dev/null || echo unknown)"
.venv/bin/prag train-meta --data "$PRAG_WORK/data/regrad/tasks.jsonl" --model "$PRAG_MODEL" --out "$RUN" \
  --prompt-file "$PROMPT" "${@:2}"
echo "done=$(date -Is)"
