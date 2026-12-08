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
| `results/` | Small CSVs and figures exported from the notebook |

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
4. The notebook downloads `member_D_<mode>_results.zip`. Copy the CSVs and PNGs into `results/`.

## Changes from the V2 plan

* **Question types.** V2 planned 1 unanswerable and 1 conflicting question per document. C's final set has 2 unanswerable questions per document and no conflicting questions, so conflicts are studied here instead, through planted facts.
* **Excerpts instead of whole documents.** The stress test uses an excerpt around the answer, not the whole document, for two reasons:
  * cost: DiNCo needs about 15 LLM calls per question;
  * a 4B model on one 16 GB GPU.

  Both versions use exactly the same window.
* **Perturbed answers.** V2 said one fact is changed per answerable question. The planted values were drafted with AI help and then checked by hand. The list is in `data/d_perturbations.json`.
* **Page numbers.** For 15 of the 60 answerable questions, the PDF page with the answer differs from C's `page` field (see `d_page_check.csv`). The second annotation records D's page independently.
