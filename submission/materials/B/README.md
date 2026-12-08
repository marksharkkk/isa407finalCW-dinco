# Part B Reproducibility Package

This folder contains the code, data, artefacts, tables, figure, and slides for Part B of the ISA407 final project. The AI-usage log is kept separately and is not part of this submission package.

Part B asks two questions:

1. Which DiNCo components matter: the number of distractors \(k\) and NLI weighting?
2. Can a cheap confidence cascade keep most of DiNCo's calibration gain at lower cost?

The short answer from the held-out test is: **the cascade hypothesis does not hold.** A cheap calibrated gate can match DiNCo on Brier/AUROC with enough dev labels, but it does not match DiNCo's ECE. NLI/SC add ranking information, not calibration. Full DiNCo remains the best-calibrated option.

## Submission mapping

The group leader can merge the Part B materials into the four submission items:

| Submission item | Part B source |
|---|---|
| `prompts.md` | Kept separately by the Part B owner; not included in this package. Merge with A/C/D logs before submission. |
| All materials for reproducibility | this folder (`code/`, `artefacts/`, `data/`, `data_raw/`, `data_subsets/`, `figures/`, scripts) |
| `group_name.pptx` | `B_slides.pptx` (merge into the group deck) |
| `README.md` | this file (merge the Part B section into the group README) |

## Contents

| Path | Contents |
|---|---|
| `code/` | B scripts plus patched copies of the official DiNCo/judge scripts |
| `artefacts/dev_1000/` | Official pipeline outputs for the 1000-question dev set |
| `artefacts/test_1000/` | Official pipeline outputs for the 1000-question held-out test set |
| `data/` | Curated CSVs used in the report tables |
| `data_raw/` | Raw result CSVs copied from the run directory |
| `data_subsets/` | Exact TriviaQA dev/test subsets (Parquet + JSONL + manifest) |
| `figures/` | Cost–calibration Pareto figure (PNG + PDF) |
| `B_report_section.md` | English draft of the Part B report section |
| `B_slides.pptx` | Slides for the Part B presentation section |
| `verify_tables.py` | Checks curated tables against raw CSVs |
| `make_pareto.py` | Reproduces the Pareto figure |

## Environment

- Python 3.11
- PyTorch 2.4.1 with CUDA 12.1
- Transformers 4.51.3, Datasets 2.21.0, Accelerate 0.34.2
- scikit-learn 1.9.1, SciPy 1.17.1
- One 24 GB GPU (RTX 3090 was used)

Install:

```bash
python -m venv env
env/bin/python -m pip install -r code/requirements.txt
```

## Models

Model weights are not included. Download:

- `Qwen/Qwen3-4B-Instruct-2507` (answer model)
- `meta-llama/Llama-3.1-8B-Instruct` (answer judge)
- `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (NLI)

The official judge script loads the judge and the answer model sequentially, so a 24 GB GPU is sufficient.

## Data

TriviaQA `rc.nocontext`:

- `data_subsets/triviaqa_dev_1000.parquet`: validation split, seed 17, 1000 questions.
- `data_subsets/triviaqa_test_1000.parquet`: training split, seed 17, 1000 questions.
- The two sets are disjoint.
- `manifest.json` records the source files, seed, and row counts.
- JSONL versions contain `question_id`, `question`, `answer`, and `aliases` for inspection.

## Reproduction

The official pipeline scripts in `code/` are minimally patched copies of the public DiNCo code. Changes are limited to:

- `--n_qst`, `--data_file`, and `--results_dir` arguments;
- `torch_dtype` instead of `dtype` for Transformers 4.51;
- a local Parquet loader that avoids HuggingFace cache locks on NFS;
- `NLI_MODEL` environment variable for a local NLI path.

They do not change the DiNCo algorithm.

### 1. Run the official pipeline on dev and test

```bash
export NLI_MODEL=/path/to/DeBERTa-v3-base-mnli-fever-anli

python code/dinco_triviaqa.py \
  --model_name /path/to/Qwen3-4B-Instruct-2507 \
  --n_qst 1000 \
  --data_file data_subsets/triviaqa_dev_1000.parquet \
  --results_dir results/dev

python code/judge_triviaqa.py \
  --model_name /path/to/Qwen3-4B-Instruct-2507 \
  --judge_name /path/to/Llama-3.1-8B-Instruct \
  --n_qst 1000 \
  --data_file data_subsets/triviaqa_dev_1000.parquet \
  --results_dir results/dev
```

Repeat the same two commands with `triviaqa_test_1000.parquet` and `results/test`.

### 2. Run B analyses

```bash
python code/b_ablation.py --results results/dev --out_dir outputs/dev --ks 1,3,4,5
python code/b_analysis.py --results results/dev --out_dir outputs/dev
python code/b_cascade_v2.py --results results/dev --out_dir outputs/dev

python code/b_gate_validate.py \
  --dev_results results/dev \
  --test_results results/test \
  --dev_data data_subsets/triviaqa_dev_1000.parquet \
  --test_data data_subsets/triviaqa_test_1000.parquet \
  --out_dir outputs/gate_validate
```

### 3. Regenerate the figure and verify tables

```bash
python make_pareto.py
python verify_tables.py
```

`verify_tables.py` compares the curated CSVs in `data/` with `data_raw/` and should print `PASS`.

## Expected headline results

Development set (1000 questions):

- DiNCo ECE 0.1313; NVC 0.1294; Verbalized 0.2673; SC 0.2763.
- NLI ablation at \(k=4\): 0.1281 with NLI vs 0.2295 without.
- \(k=4\) is the best candidate count; \(k=5\) is slightly worse.

Held-out test (1000 disjoint questions):

- Calibrated DiNCo ECE 0.0275; cheap gate ECE 0.0473.
- Paired gate-vs-DiNCo ECE difference +0.0218, 95% CI [0.0002, 0.0419], \(p=0.048\).
- Brier and AUROC differences are not significant.
- Full DiNCo remains the best-calibrated option; partial cascade escalation is not a free lunch.

## Notes and deviations

- The answer judge is Llama-3.1-8B-Instruct, not Qwen3-4B as in the V2 proposal.
- The V2 proposal planned 300 TriviaQA questions; this package uses 1000 dev and 1000 held-out test questions.
- Latency and token counts were not measured; calls are a coarse proxy.
- Results cover one model and one dataset. They should not be generalized to other models or document QA without further experiments.
- No non-English evaluation inputs are used in Part B; TriviaQA is English.

## AI usage

The Part B AI-usage log is kept separately by the Part B owner. It is not included in this reproducibility package.
