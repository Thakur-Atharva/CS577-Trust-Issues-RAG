#!/usr/bin/env bash
# The report's tables, figures and quoted numbers, built from the result files in outputs/ and, for
# Figure 2, one question's cached scores in cache/. CPU only, seconds. Run by scripts/reproduce_cpu.sh.
#   bash scripts/make_report.sh            # outputs/ -> outputs/report/
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=outputs
OUT=outputs/report
P="uv run python"
$P scripts/make_tables.py --results "$SRC" --out "$OUT"
$P scripts/figure1_what_each_sees.py --out "$OUT"
$P scripts/figure2_method.py --cache cache --out "$OUT"
$P scripts/figure3_by_size.py --results "$SRC" --out "$OUT"
$P scripts/figure4_motivation.py --results "$SRC" --out "$OUT"
