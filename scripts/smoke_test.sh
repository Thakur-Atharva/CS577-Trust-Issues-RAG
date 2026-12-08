#!/usr/bin/env bash
# A few minutes on one GPU: every GPU stage on one RAMDocs conflict question (ramdocs_0073) and its clean
# twin, with Qwen2.5-0.5B-Instruct as both generator and scorer, then the analysis and the effect table.
# Its scores go to cache/Qwen2.5-0.5B-Instruct_smoke/ and its candidates to cache/candidates/Qwen2.5-0.5B-Instruct/,
# so a full run, which uses the 7B model's candidates, is not affected.
set -euo pipefail
cd "$(dirname "$0")/.."
R="uv run python scripts/run_method.py"
M=Qwen/Qwen2.5-0.5B-Instruct
Q="--qids ramdocs_0073 --kinds conflict twin"
$R --stage a --generator $M $Q
$R --stage b --scorer $M --generator $M --tag _smoke $Q
$R --stage solo --scorer $M --generator $M --tag _smoke $Q
$R --stage nli $Q
uv run python scripts/analyze.py --scorer Qwen2.5-0.5B-Instruct_smoke --generator Qwen2.5-0.5B-Instruct
uv run python scripts/show_question.py --scorer Qwen2.5-0.5B-Instruct_smoke --qid ramdocs_0073
uv run python scripts/show_question.py --scorer Qwen2.5-0.5B-Instruct_smoke --qid ramdocs_0073_twin
