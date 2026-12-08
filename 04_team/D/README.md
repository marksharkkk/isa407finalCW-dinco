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

**How to run.**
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
| answer (both answerable) | 60 | 0.833 (50/60) | | Wilson 95% CI 0.72–0.91 |
| page (both answerable) | 60 | 0.517 (31/60) | | Wilson 95% CI 0.39–0.64 |

* **Labels.** Both kappas are above 0.8, so agreement is near-perfect. The two annotators chose the same 20 unanswerable questions. There are two type disagreements (`d_disagreements.csv`):
  * DOC03_Q2: D labelled it `conditional` because the answer combines facts from two pages;
  * DOC08_Q5: D labelled it `single_answer`, C labelled it `conditional`.
* **Answers.** For the 60 answerable questions:
  * 38 matched automatically;
  * D judged 12 more by hand as the same answer, mostly different formats such as `0.75` vs `75.0%`;
  * 3 were judged partly the same;
  * 7 were judged different (`d_answer_review.xlsx`).
* **Pages.** The page is the least reliable label. D often cited page 1 when the abstract restates the fact. For DOC02, DOC09 and DOC10, C's page is often one page off from where the text is in the PDF (`d_page_check.csv`).

## Results: stress test (full run, 60 questions, Tesla T4)

**Labels.** The official LLM judge (no document) mislabels some near-identical numeric answers: it accepted "bge-small-en-v1.5" as matching "all-mpnet-v2" and "39.4%" as matching "41.9%". Because every perturbation is a lexical edit, `d_analysis.py` decides which version of the edited fact an answer contains from the tokens that differ between the gold and the planted answer. The judge is used only for the one pure word-swap item and as a second check on correctness. The judge alone agrees with the final truth label on 94.2% of the 120 answers. The 8 rows where they differ are listed in `results/d_label_audit.csv`; all 8 were checked by hand.

| | original excerpt | perturbed excerpt |
|---|---|---|
| answer contains the true fact | 58/60 | 2/60 |
| answer contains the planted fact | 0/60 | **56/60 (93.3%, 95% CI 84.1–97.4)** |
| neither | 2/60 | 2/60 |
| mean DiNCo confidence | 0.933 | 0.954 |
| DiNCo ECE vs the true fact | 0.042 | 0.932 |
| DiNCo ECE vs what the excerpt says | 0.042 | 0.053 |
| answers with DiNCo ≥ 0.8 that are wrong about the true fact | 0 | 54 |

* **The model repeats the planted fact almost every time.** Planted-fact answers: all 27 entity edits and 29 of 33 number edits. The two answers that kept the true value are partial-conflict items: the benchmark name still says "15", and the prior [0.0, 0.6, 0.4] is repeated elsewhere in the excerpt.
* **Confidence does not drop.** Mean shift (perturbed − original), with 95% paired bootstrap CI and Wilcoxon p:

  | method | shift | 95% CI | Wilcoxon p |
  |---|---|---|---|
  | DiNCo | +0.021 | [−0.004, 0.049] | 0.79 |
  | Verbalized | +0.024 | [0.000, 0.065] | not reported |
  | Self-consistency | +0.014 | [−0.006, 0.039] | not reported |

  An AUROC near 0.5 for every method (0.48–0.51) means confidence cannot tell the misleading excerpt from the original. On the 55 questions answered with the true fact on the original excerpt and with the planted fact on the perturbed one, DiNCo moves from 0.951 to 0.961.
* **Reading.** On the original excerpts DiNCo is well calibrated: ECE 0.042, AUROC 0.994, and the only low-confidence answers are the wrong ones. But its distractors, P(true) and samples are all generated from the same excerpt. So DiNCo measures how sure the model is about *what the text says*, not whether the text is true. It is calibrated to the document (ECE 0.053), not to the world (ECE 0.932).
* **Limits.**
  * One 4B model.
  * Excerpts rather than whole documents.
  * One planted fact per question.
  * The planted values are plausible but were not checked against domain experts.
  * 60 paired questions, so rates have wide intervals.

## Changes from the V2 plan

* **Question types.** V2 planned 1 unanswerable and 1 conflicting question per document. C's final set has 2 unanswerable questions per document and no conflicting questions, so conflicts are studied here instead, through planted facts.
* **Excerpts instead of whole documents.** The stress test uses an excerpt around the answer, not the whole document, for two reasons:
  * cost: DiNCo needs about 15 LLM calls per question;
  * a 4B model on one 16 GB GPU.

  Both versions use exactly the same window.
* **Perturbed answers.** V2 said one fact is changed per answerable question. The planted values were drafted with AI help and then checked by hand. The list is in `data/d_perturbations.json`.
* **Page numbers.** For 15 of the 60 answerable questions, the PDF page with the answer differs from C's `page` field (see `d_page_check.csv`). The second annotation records D's page independently.
