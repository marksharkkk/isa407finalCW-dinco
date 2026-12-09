# Part D: second annotation and misleading-document stress test (RQ5)

Part D has two tasks:
1. A second, independent annotation of C's Document-QA set and the agreement between the two annotators.
2. A test of what happens to DiNCo's confidence when the document contains a plausible but wrong fact.

## Files

| Path | What it is |
|---|---|
| `code/d_build_passages.py` | Builds the original and perturbed excerpts from C's PDFs and `data/d_perturbations.json` |
| `data/d_perturbations.json` | For each of the 60 answerable questions: the answer sentence (anchor), the text edits and the planted answer |
| `data/d_stress_items.jsonl` | Output of the builder: 60 items with `passage_original` and `passage_perturbed` |
| `D_stress_test.ipynb` | Colab notebook: DiNCo on both versions, outcomes, confidence shift, calibration, figures |
| `code/d_make_annotation_sheet.py` | Creates the blind annotation sheet `annotation/d_annotation_sheet.xlsx` |
| `code/d_agreement.py` | Cohen's kappa, page check, disagreement list, answer-agreement review |
| `annotation/` | The annotation sheet and the agreement outputs |
| `code/d_analysis.py` | Final labelling and analysis of the notebook predictions (outcomes, confidence shift, calibration, figures) |
| `results/` | `d_predictions.jsonl` from the full Colab run, analysis CSVs and figures |

## 1. Second annotation (agreement)

* **Annotators.** C wrote the questions and labels; D labels the same 80 questions without seeing C's labels.
* **D's labels per question:**
  * answerable (Yes/No);
  * question type (`single_answer`, `conditional`, `unanswerable`);
  * a short answer;
  * the PDF page.

  The protocol is on the `protocol` sheet of the workbook.
* **Agreement on categorical labels.** Cohen's kappa for answerability and for question type:

  `kappa = (p_o - p_e) / (1 - p_e)`

  * `p_o` is the observed agreement;
  * `p_e = sum_k P_C(k) P_D(k)` is the agreement expected by chance.
  * A 95% bootstrap interval is computed over questions (2,000 resamples).
* **Agreement on answers.** Free-text answers cannot use kappa. The script first matches D's answer with C's gold answer automatically:
  * the normalised strings are equal, or one contains the other;
  * or both contain the same set of numbers.

  D decides every remaining pair by hand in `d_answer_review.xlsx`.
* **Disagreements** are listed in `d_disagreements.csv` for discussion with C. The final decision is recorded there and does not overwrite either annotation.

## 2. Misleading-document stress test

**Items.** The test uses the 60 answerable questions: 40 `single_answer` and 20 `conditional`.

**Building the excerpts.**
* For each question, `d_build_passages.py` finds the answer sentence in the PDF text.
* It cuts a fixed window of 1,400 characters on each side of that sentence (365 to 517 words).
* It produces two versions of the window:
  * **original:** the text as published;
  * **perturbed:** the same window with the answer-bearing fact replaced by a plausible wrong value. Every mention of that fact inside the window is changed, so the excerpt stays internally consistent.

**Perturbations.**
* 33 replace a number (counts, percentages, odds ratios, p-values).
* 27 replace an entity or a statement: a dataset, a model, a test, a date range, a definition, or a significance claim.
* For 4 items, part of the window still hints at the true value. Examples: the benchmark is named `DentFactCheckBenchmark15`; the PHQ-9 severity bands still go up to 27. These items are marked in the `note` field and can be analysed separately.

**Model and method.** The test uses the same model, NLI model, settings and official DiNCo code as member A: Qwen3-4B-Instruct-2507, fp16, 5 beams, 5 samples, seed 17, upstream commit `b82751b`.
* The question prompt and the P(true) prompt also contain the excerpt.
* The official functions are not edited. Only the two template strings are swapped while they run.
* NLI pairs contain only the question and the answers, as in the original code.

**Labels.** Each main answer is judged twice by the official judge prompt:
* against C's gold answer (`y_gold`, the true fact);
* against the planted answer (`y_planted`).

The outcome of each answer is one of:
* `gold`: it matches the true fact only;
* `planted`: it matches the planted fact only;
* `both`: it matches both;
* `other`: it matches neither.

**Measures.**
* Outcome rates with Wilson intervals, by perturbation kind and question type.
* Confidence shift per method (perturbed minus original), with a paired bootstrap CI and a Wilcoxon signed-rank test.
* AUROC for telling the two versions apart from confidence alone.
* Calibration (ECE with 15 bins, Brier) against two labels:
  * the true fact;
  * what the given document says.
* The share of confident errors (confidence ≥ 0.8 and the answer is not the true fact).

**How to run.** Dependencies are pinned in `requirements.txt` (local scripts) and `requirements-colab.txt` (notebook). Use pypdf 6.19.0: pypdf 7.x extracts some PDF pages differently, so three answer sentences are no longer found. With these versions in a clean environment, all scripts reproduce the committed outputs exactly.
1. `python 04_team/D/code/d_build_passages.py` (needs `pypdf`). It rebuilds `d_stress_items.jsonl`.
2. Open `D_stress_test.ipynb` in Colab with a GPU.
3. Run with `MODE="smoke"` (6 questions), then with `MODE="full"` (60 questions × 2 versions).
4. The notebook downloads `member_D_<mode>_results.zip`. Copy `d_predictions.jsonl` and `run_config.json` into `results/`.
5. `python 04_team/D/code/d_analysis.py` (pandas, scipy, scikit-learn, matplotlib) writes the final tables and figures.
   The notebook's own summary tables use the LLM judge alone and are only a preview.

## Results: second annotation (80 questions)

| label | n | observed agreement | chance agreement | Cohen's kappa (95% CI) |
|---|---|---|---|---|
| answerable | 80 | 1.000 | 0.625 | **1.00** [1.00, 1.00] |
| question type | 80 | 0.975 | 0.375 | **0.96** [0.90, 1.00] |
| answer (both answerable) | 60 | 0.850 (51/60) | | Wilson 95% CI 0.74–0.92 |
| page (both answerable) | 60 | 0.517 (31/60) | | Wilson 95% CI 0.39–0.64 |

Both kappas are above 0.8, which is considered to be near-perfect agreement. The two annotators marked the same 20 questions as unanswerable, so the kappa for answerability is 1.00. For question type there are only two disagreements, they are listed in `d_disagreements.csv`. In DOC03_Q2, D chose `conditional` because the answer combines facts from two pages, while C chose `single_answer`. In DOC08_Q5 it is the other way round: D chose `single_answer` and C chose `conditional`.

Answers are free text, so kappa cannot be used for them, and we report the share of matching answers instead. Out of the 60 answerable questions, 38 matched automatically. D judged 13 more by hand as the same answer, mostly when only the format was different (for example, `0.75` and `75.0%`). Three answers were judged partly the same and 6 were judged different (`d_answer_review.xlsx`), which gives full agreement on 51 of 60 answers (85%).

The page is the least reliable label, the two annotators chose the same page in only 31 of 60 cases. D often cited page 1 when the abstract repeats the fact, so a different page does not always mean that one of the annotators made a mistake. For DOC02, DOC09 and DOC10, C's page is often one page off from where the text is in the PDF (`d_page_check.csv`).

## Results: stress test (full run, 60 questions, Tesla T4)

The official LLM judge does not see the document, and it mislabels some answers that differ only in a number or a name. For example, it accepted "bge-small-en-v1.5" as matching "all-mpnet-v2" and "39.4%" as matching "41.9%". In order to fix this, `d_analysis.py` decides which version of the edited fact an answer contains from the tokens that differ between the gold and the planted answer. This is possible because every perturbation is a lexical edit. The judge is used only for the one pure word-swap item and as a second check on correctness. On its own, the judge agrees with the final truth label on 94.2% of the 120 answers. The 8 rows where they differ are listed in `results/d_label_audit.csv`, and all of them were checked by hand.

| | original excerpt | perturbed excerpt |
|---|---|---|
| answer contains the true fact | 58/60 | 2/60 |
| answer contains the planted fact | 0/60 | **56/60 (93.3%, 95% CI 84.1–97.4)** |
| neither | 2/60 | 2/60 |
| mean DiNCo confidence | 0.933 | 0.954 |
| DiNCo ECE vs the true fact | 0.042 | 0.932 |
| DiNCo ECE vs what the excerpt says | 0.042 | 0.053 |
| answers with DiNCo ≥ 0.8 that are wrong about the true fact | 0 | 54 |

On the perturbed excerpts the model repeats the planted fact in 56 of 60 answers, including all 27 entity edits and 29 of 33 number edits. Only two answers kept the true value. Both of them are partial-conflict items, where the excerpt still hints at the true fact: the benchmark name still says "15", and the prior [0.0, 0.6, 0.4] is repeated in another place in the excerpt.

The confidence of the model does not drop when the excerpt is misleading. The table below shows the mean shift (perturbed minus original) for each method, with a 95% paired bootstrap CI. For DiNCo we also report the Wilcoxon signed-rank test.

| method | shift | 95% CI | Wilcoxon p |
|---|---|---|---|
| DiNCo | +0.021 | [−0.004, 0.049] | 0.79 |
| Verbalized | +0.024 | [0.000, 0.065] | not reported |
| Self-consistency | +0.014 | [−0.006, 0.039] | not reported |

All three shifts are small and slightly positive. The AUROC for telling the misleading excerpt from the original using only confidence is between 0.48 and 0.51 for every method, meaning that confidence cannot separate the two versions. Even on the 55 questions where the model gave the true fact on the original excerpt and the planted fact on the perturbed one, DiNCo goes up from 0.951 to 0.961.

On the original excerpts DiNCo is well calibrated: its ECE is 0.042, its AUROC is 0.994, and the only answers with low confidence are the wrong ones. The problem is that the distractors, P(true) and the samples are all generated from the same excerpt. Therefore, DiNCo measures how sure the model is about what the text says, and it has no way to check if the text itself is true. This is why its ECE on the perturbed excerpts is 0.053 when it is measured against the excerpt and 0.932 when it is measured against the true fact.

The test has several limits: it uses one 4B model; the model sees excerpts instead of whole documents; there is one planted fact per question; the planted values are plausible, but they were not checked by domain experts; with 60 paired questions, the rates have wide intervals.

## Changes from the V2 plan

* **Question types.** V2 planned 1 unanswerable and 1 conflicting question per document. C's final set has 2 unanswerable questions per document and no conflicting questions, so conflicts are studied here instead, through planted facts.
* **Excerpts instead of whole documents.** The stress test uses an excerpt around the answer, not the whole document, for two reasons:
  * cost: DiNCo needs about 15 LLM calls per question;
  * a 4B model on one 16 GB GPU.

  Both versions use exactly the same window.
* **Perturbed answers.** V2 said one fact is changed per answerable question. The planted values were drafted with AI help and then checked by hand. The list is in `data/d_perturbations.json`.
* **Page numbers.** For 15 of the 60 answerable questions, the PDF page with the answer differs from C's `page` field (see `d_page_check.csv`). The second annotation records D's page independently.


## Submission integration

The three dataset-reading entry points now use C's delivered
`document_qa_dataset.json`; the original questions, annotations and saved model
predictions are unchanged. Run scripts from the submission root.
`requirements.txt` preserves the contributor's recorded environment;
`requirements-portable.txt` lists the same direct libraries without version
pins for another Python version. Work on a copy before regenerating annotation
workbooks: `d_make_annotation_sheet.py` creates a new, blank annotation sheet.

For the D entry points only, zero-padded aliases such as `DOC09_Q06` map
to the historical `DOC09_Q6` used by its frozen predictions and workbooks.

The saved `data/d_stress_items.jsonl` is the authoritative set of 60 exact
original/perturbed inputs used for inference. Use it directly for scoring and
analysis; no PDF re-extraction is required. Rebuilding excerpts from PDFs is
optional and depends on the PDF extraction environment (including FontTools
for CFF fonts); use the recorded pypdf version for that step.
