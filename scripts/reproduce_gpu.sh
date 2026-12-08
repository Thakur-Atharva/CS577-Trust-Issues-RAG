#!/usr/bin/env bash
# Every GPU run behind the report, in order. Everything is cached under cache/; a finished question is
# skipped when a run is restarted. Then run scripts/reproduce_cpu.sh.
#   bash scripts/reproduce_gpu.sh            # Qwen2.5 scorers (one GPU with 24 GB is enough)
#   bash scripts/reproduce_gpu.sh --35b URL  # also Qwen3.5-35B-A3B on a vLLM server at URL (see README)
set -euo pipefail
cd "$(dirname "$0")/.."
R="uv run python scripts/run_method.py"
SCORERS="Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct"

# RAMDocs: conflict questions, natural no-conflict questions, clean twins and injected twins.
$R --stage a                                   # Pass A: Qwen2.5-7B-Instruct lists the candidate answers
$R --stage nli                                 # sentence-pair NLI baseline (no LLM)
for s in $SCORERS; do
  # The injected twins (Section 5.3) are scored with the 1.5B model only.
  K="--kinds conflict natural_neg twin"; [[ "$s" == *1.5B* ]] && K=""
  $R --stage b --scorer "$s" $K                # 64 masks, full context, delete-one, and the yes/no question
  $R --stage solo --scorer "$s" $K             # each document alone
done
# Section 5.4: the 1.5B model lists its own candidates (no 7B generator).
SELF="--scorer Qwen/Qwen2.5-1.5B-Instruct --generator Qwen/Qwen2.5-1.5B-Instruct --kinds conflict natural_neg twin"
$R --stage a --generator Qwen/Qwen2.5-1.5B-Instruct --kinds conflict natural_neg twin
$R --stage b $SELF --tag _selfcand
$R --stage solo $SELF --tag _selfcand

# NatConfQA: the yes/no candidates are fixed, so there is no Pass A.
$R --dataset natconfqa --stage fixed
$R --dataset natconfqa --stage nli
for s in $SCORERS; do
  $R --dataset natconfqa --stage b --scorer "$s"
  $R --dataset natconfqa --stage solo --scorer "$s"
done
# Section 6: the 7B scorer's earlier 32-mask run on NatConfQA. (Our run scored it on a vLLM server; the local
# scorer computes the same quantity, but its floats can differ slightly.)
$R --dataset natconfqa --stage b --scorer Qwen/Qwen2.5-7B-Instruct --n-masks 32 --tag _n32

# Qwen3.5-35B-A3B: forward passes on a vLLM server (README, "The 35B-A3B scorer").
if [[ "${1:-}" == "--35b" ]]; then
  V="--backend vllm --base-url ${2:?give the server URL, e.g. http://localhost:8000/v1} --scorer Qwen/Qwen3.5-35B-A3B"
  for ds in ramdocs natconfqa; do
    $R --dataset $ds --stage b $V --kinds conflict natural_neg twin
    $R --dataset $ds --stage solo $V --kinds conflict natural_neg twin
  done
fi
