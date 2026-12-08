# Trust Issues: Pinpointing Where Retrieved Evidence Disagrees

This repository contains the code for our CS 577 Natural Language Processing final project (Atharva Thakur, Kaivalya Agrawal and
Devansh Khandelwal). 

Our method detects whether the documents retrieved for a question give conflicting
answers, and it says which document supports which answer. A small open model scores every candidate answer
by teacher forcing while random subsets of the documents are hidden. A sparse linear fit then estimates each
document's effect on each answer, and documents that raise different answers are on different sides.

Our report, [Trust Issues: Pinpointing Where Retrieved Evidence Disagrees](report/Trust_Issues_report.pdf),
describes the method and the results. The section, table, figure and appendix names in this README refer to
that report. Its LaTeX source is in `report/`, and the files in `report/tables/` and `report/figures/` are the
ones that `scripts/make_report.sh` writes to `outputs/report/`.

The README covers three tasks, from cheapest to most expensive:

1. setting up the environment (`setup.sh`, a few minutes);
2. running a smoke test of the whole pipeline on one question (one GPU, a few minutes);
3. reproducing every result in the report (GPU runs that add up to about 15 GPU-hours, then about 5
   minutes of CPU work that builds the tables and figures).

## 1. Setup

The code needs Linux, uv and, for the GPU steps, an NVIDIA GPU with driver version 580 or newer. From the
top folder of the repository, run:

```bash
bash setup.sh
```

The script creates `.venv/` with the exact package versions in `uv.lock`, downloads the two datasets, and
runs the CPU unit tests. The environment uses Python 3.12, the version we used for our runs, and uv downloads
it if the machine does not have it. The pinned torch 2.15.0 is the build for CUDA 13.2. Its wheel brings its
own CUDA libraries, so no CUDA toolkit needs to be installed. RAMDocs (`HanNight/RAMDocs`) goes into the
Hugging Face cache, and NatConfQA (ContraQA v1.0, about 25 MB, from a fixed commit of its GitHub repository)
goes into `data/raw/natconfqa/`. Models download from the Hugging Face Hub on first use, and none of them
needs a login.

The downloads need disk space: about 6 GB for the uv package cache and the environment, 3 GB for the smoke
test's models, about 27 GB for all the Qwen2.5 models of a full run, and about 67 GB more for Qwen3.5-35B-A3B.
To keep them off a small home directory, set `UV_CACHE_DIR` and `HF_HOME` before running anything.

All commands below are run from the top folder. Python scripts run through `uv run`, which uses the
environment that `setup.sh` created; the shell scripts call `uv run` themselves.

## 2. Smoke test (one GPU, a few minutes)

```bash
bash scripts/smoke_test.sh
```

The smoke test runs every GPU stage on one RAMDocs conflict question (`ramdocs_0073`) and on its clean twin,
using Qwen2.5-0.5B-Instruct as both the candidate generator and the scorer. It then fits the effect table and
prints it, with each document's side and the conflict score M2. For the conflict question, two documents
should push one answer and the third document the other, so M2 is positive. The clean twin has only one
candidate answer besides "unknown", so M2 is 0. The smoke test downloads Qwen2.5-0.5B-Instruct and the NLI
model `cross-encoder/nli-deberta-v3-large` (about 3 GB together). Its scores go to cache folders whose names
end in `_smoke`, and its candidate lists go to `cache/candidates/Qwen2.5-0.5B-Instruct/`, so a later full run,
which uses the 7B model's candidate lists, is not affected.

The GPU unit tests check that scoring is deterministic and that it matches a slower reference implementation:

```bash
uv run pytest -m gpu
```

## 3. Reproduce the results

### GPU runs

```bash
bash scripts/reproduce_gpu.sh
```

This script runs every GPU stage behind the report, in order, and caches each question's output under
`cache/`. A restarted run skips the questions that are already cached. The stages are:

| Stage (`scripts/run_method.py --stage`) | What it computes | GPU time in our runs |
|---|---|---|
| `a` | Pass A: Qwen2.5-7B-Instruct lists candidate answers for every RAMDocs item | 0.4 h |
| `b` | Pass B: each scorer's log-probability of every candidate under 64 random masks, plus the full context, the delete-one-document contexts, and the yes/no question | 0.3 h (0.5B) to 1.3 h (7B) on RAMDocs; 1.5 to 1.9 h per scorer on NatConfQA |
| `solo` | each document read alone by the scorer | under 0.1 h per scorer |
| `nli` | sentence-pair NLI baseline (DeBERTa-v3-large, no LLM) | 0.5 h on RAMDocs, 1.5 h on NatConfQA |
| `fixed` | NatConfQA's fixed candidates (Yes, No, unknown); no model | seconds |

The times are the per-question timings stored in our caches, summed. They come from several workstation GPUs
with 24 to 96 GB of memory, and they add up to about 15 GPU-hours for the Qwen2.5 scorers; we ran stages in
parallel on several GPUs. Every Qwen2.5 model fits on one GPU with 24 GB of memory. The script also runs two
smaller experiments: the 1.5B model listing its own candidates instead of using the 7B generator (Section 5.4),
and the 7B scorer with 32 masks on NatConfQA (Section 6). Our 32-mask run scored the 7B model through a vLLM
server; the script scores it locally, which computes the same quantity but can differ in the last digits.

**The 35B-A3B scorer.** Qwen3.5-35B-A3B was scored through a vLLM server, because our local scorer reuses one
prompt's key-value cache across candidates, and that does not work with this model's linear-attention layers.
The server needs one GPU with at least 80 GB of memory. The client sends token ids, so the scores are computed
exactly as in the local code (`src/trust_issues/remote.py`). To include this scorer, start a server in a
separate environment and pass its address to the script:

```bash
uv venv .venv-vllm && uv pip install --python .venv-vllm vllm==0.33.0
.venv-vllm/bin/vllm serve Qwen/Qwen3.5-35B-A3B --enable-prefix-caching --language-model-only \
    --max-model-len 32768 --gpu-memory-utilization 0.92 --port 8000 &
bash scripts/reproduce_gpu.sh --35b http://localhost:8000/v1
```

The 35B-A3B runs took about 3 GPU-hours. Without them, the 35B-A3B entries of the tables and figures stay
empty, and the other results are unaffected.

### From the caches to the tables and figures

```bash
bash scripts/reproduce_cpu.sh
```

This script needs no GPU and takes about 5 minutes. It reads the caches, writes the result files to
`outputs/` (listed in the next section), and then builds the report's tables and figures from them in
`outputs/report/`:

- the rows of every table, under the file names that the report's LaTeX source includes
  (`table1_same_model.tex`, `table2_sidef1_by_size.tex`, `tableC_*.tex` and `tableD_*.tex`);
- the four figures, `figure1_what_each_sees.pdf` to `figure4_motivation.pdf`;
- `numbers_in_text.md`, which lists the results quoted in the report's text, each with the file it comes
  from. Dataset statistics, such as the number of questions and documents, follow from the data loaders.

Figure 2 is drawn from the cached scores of one RAMDocs question, `ramdocs_0073`, with the 1.5B scorer.
To rebuild only the tables and figures after the result files exist, run `bash scripts/make_report.sh`.

GPU floating-point results depend slightly on the hardware and on batching, so rerun scores can differ from
ours in the last digits. The bootstrap intervals use fixed seeds. Two kinds of numbers in the report were not
computed from the caches that these scripts produce. First, the NatConfQA results for the 0.5B and 3B scorers
come from an earlier run of the same detection protocol on another machine, which did not include the NLI
baseline; the report's Full Detection Results appendix says so. A rerun computes them with the scripts here. Second, the seconds
per question in Section 5.4 were measured on one RTX 4090 with 64 masks. A rerun records its own timings, on
its own GPU, as `seconds_median` in each `outputs/detection/` file.

## Where each result comes from

| Report | Script | Result file in `outputs/` |
|---|---|---|
| Table 1, Figure 3, Full Detection Results appendix | `evaluate_detection.py` | `detection/{dataset}_{scorer}.json` |
| Table 1, Table 2 (side F1) | `evaluate_sides.py` | `side_f1/{scorer}.json` |
| Section 5.3 (injection control) | `evaluate_detection.py` | `detection/ramdocs_Qwen2.5-1.5B-Instruct.json`, key `injection` |
| Section 5.4 (asking larger models; own candidates) | `compare_models.py`; `evaluate_detection.py` and `evaluate_sides.py` on `Qwen2.5-1.5B-Instruct_selfcand` | `compare_models.json`; the `detection/` and `side_f1/` files ending in `_selfcand` |
| Section 5.4 (seconds per question) | `evaluate_detection.py` | `detection/ramdocs_Qwen2.5-1.5B-Instruct.json`, key `seconds_median` |
| Section 6 (read-out setting of the 7B scorer on NatConfQA) | `setting_stability.py` | `setting_stability.json` |
| Section 6 and Implementation Details appendix (candidate lists) | `candidate_recall.py` | `candidate_recall_{generator}.json` |
| Implementation Details appendix (settings, question types, redundancy, mask count) | `extra_analyses.py` | `extra_analyses_Qwen2.5-1.5B-Instruct.json` |
| Introduction, Figure 4 (motivation) | `motivation_stats.py` | `motivation_Qwen2.5-7B-Instruct.json` |
| Figure 2 | `figure2_method.py` | reads `cache/` directly |

## Notes on the code

- **Labels never reach the method.** The loaders return the question and documents separately from the
  labels, and only the code under `src/trust_issues/eval/` and the evaluation scripts read the labels.
- **Read-out settings are chosen on the validation split.** For detection, `trust_issues.eval.detection`
  searches the score normalization, the strength definition (range, margin or positive push) and the
  threshold tau. For sides, `trust_issues.eval.sides` searches the strength (margin or range) and tau, and a
  document takes a side only if its push toward that answer is positive.
- **Pass A keeps up to six candidate answers plus "unknown"**, so a question has at most seven candidates.

## Code layout

```
setup.sh, pyproject.toml, uv.lock   environment
configs/default.yaml                seed, validation split size, models, Pass A and Pass B settings
src/trust_issues/
  data/          RAMDocs and NatConfQA loaders; labels are kept apart from what the method sees
  prompts.py     the prompt built from a subset of the documents
  candidates.py  Pass A: candidate answers from each document alone, full-context samples, a list prompt and
                 a closed-book answer, clustered by bidirectional entailment, plus "unknown"
  masks.py       i.i.d. Bernoulli(1/2) masks, seeded per question
  scoring.py     Pass B: teacher-forced log-probability of each candidate, including the end-of-turn token
  remote.py      the same scoring through a vLLM server (35B-A3B)
  pipeline.py    one question: masks, full context, delete-one contexts and the yes/no question
  attribution.py the lasso fit that turns the scores into the effect table W (Banzhaf value estimates)
  conflict.py    read-outs from W: each document's side, the support per answer, M2 and the split ratio rho
  baselines/     sentence-pair NLI
  eval/          clean and injected twins, the validation split, the detection protocol, side F1
scripts/
  run_method.py                  GPU stages (a, fixed, b, solo, nli)
  analyze.py                     caches -> per-question scores of every method (outputs/analysis/)
  evaluate_detection.py          matched AUROC, intervals, injection control
  evaluate_sides.py              side F1
  compare_models.py, extra_analyses.py, setting_stability.py, candidate_recall.py, motivation_stats.py
  make_tables.py, figure1-4_*.py the report's tables and figures (make_report.sh runs them all)
  show_question.py               print one question's effect table, sides and M2
  reproduce_gpu.sh, reproduce_cpu.sh, smoke_test.sh, download_data.py
tests/                           unit tests (the GPU tests are marked `gpu`)
report/                          the report: PDF, LaTeX source, and the tables and figures it includes
```

## License

The code is released under the MIT License (see `LICENSE`).

## Citation

If you use this code or build on our method, please cite our report:

```bibtex
@techreport{agrawal2026trustissues,
  author      = {Agrawal, Kaivalya and Thakur, Atharva and Khandelwal, Devansh},
  title       = {Trust Issues: Pinpointing Where Retrieved Evidence Disagrees},
  institution = {Purdue University},
  year        = {2026},
  url         = {https://github.com/Thakur-Atharva/CS577-Trust-Issues-RAG}
}
```

The same citation is in `CITATION.cff`, which GitHub uses for the "Cite this repository" button in the
sidebar of the repository page. The button gives the citation in BibTeX and APA formats.
