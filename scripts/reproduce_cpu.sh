#!/usr/bin/env bash
# From the GPU caches to the report's numbers, tables and figures. CPU only, about 5 minutes.
#   bash scripts/reproduce_cpu.sh
# Writes outputs/analysis, outputs/detection, outputs/side_f1 and the other result files in outputs/, then
# builds the report's tables and figures from them in outputs/report/.
set -euo pipefail
cd "$(dirname "$0")/.."
P="uv run python"

for s in Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct Qwen2.5-3B-Instruct Qwen2.5-7B-Instruct Qwen3.5-35B-A3B; do
  if [[ ! -d cache/$s ]]; then echo "skipping $s: no cache/$s"; continue; fi
  $P scripts/analyze.py --scorer "$s"
  $P scripts/evaluate_detection.py --dataset ramdocs --scorer "$s"
  $P scripts/evaluate_sides.py --scorer "$s"
  if compgen -G "cache/$s/natconfqa_*.npz" > /dev/null; then
    $P scripts/evaluate_detection.py --dataset natconfqa --scorer "$s"
  fi
done
if [[ -d cache/Qwen2.5-1.5B-Instruct_selfcand ]]; then
  $P scripts/analyze.py --scorer Qwen2.5-1.5B-Instruct_selfcand --generator Qwen2.5-1.5B-Instruct
  $P scripts/evaluate_detection.py --dataset ramdocs --scorer Qwen2.5-1.5B-Instruct_selfcand
  $P scripts/evaluate_sides.py --scorer Qwen2.5-1.5B-Instruct_selfcand
  $P scripts/candidate_recall.py --generator Qwen2.5-1.5B-Instruct
fi
if [[ -d cache/Qwen2.5-7B-Instruct_n32 ]]; then
  $P scripts/analyze.py --scorer Qwen2.5-7B-Instruct_n32 --prefix natconfqa_
  $P scripts/evaluate_detection.py --dataset natconfqa --scorer Qwen2.5-7B-Instruct_n32
  $P scripts/setting_stability.py
fi
$P scripts/extra_analyses.py --scorer Qwen2.5-1.5B-Instruct
$P scripts/compare_models.py
$P scripts/candidate_recall.py --generator Qwen2.5-7B-Instruct
$P scripts/motivation_stats.py

bash scripts/make_report.sh
