# Document QA Dataset

This folder contains the Document QA dataset used in Part C of the project.

The dataset consists of 10 research papers and 80 questions (8 questions per document). It is designed to evaluate LLM performance on document-based question answering across different subject areas and question types.

## Folder structure

- `docs/` — original research papers in PDF format.
- `json.ipynb` — dataset annotations in JSON format, including questions, reference answers, evidence quotes, page numbers, question types, and answerability labels.
- `document_qa_dinco.ipynb` — experimental pipeline and results analysis.
- `results/` — saved experimental results, metrics, and figures.
- `prompts.md` — documentation of AI assistance.

## Document selection

The selection aimed to ensure that:
- documents cover a variety of research domains rather than a single specialized field
- papers contain sufficiently detailed information, including specific facts, numerical results, tables, and methodological details

## Question structure

Each document has 8 questions, categorized by type:
- `single_answer` — questions requiring retrieval of a specific fact
- `conditional` — questions requiring consideration of a particular condition, subgroup, or experimental context
- `unanswerable` — questions that cannot be answered using the information provided in the document

## Annotation fields

Each question contains:
- `question_id` — unique question identifier
- `question` — question text
- `question_type` — question category
- `gold_answer` — reference answer
- `evidence_quote` — supporting excerpt from the source document, if answerable
- `page` — page containing the evidence, if answerable
- `answerable` — whether the question can be answered using the document

## Experimental setup

The experiment evaluates the effectiveness of DiNCo for confidence estimation in document-based question answering.

The original DiNCo implementation is adapted from TriviaQA to document QA, where the model receives both the question and the document context.

### Models

- `Qwen/Qwen3-4B-Instruct-2507` — answer generation and verbalized confidence estimation.
- `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` — natural language inference.
- `Qwen/Qwen3-8B` — additional answer evaluation.

### Confidence estimation methods

- **Verbalized confidence** — estimated probability that the generated answer is correct.
- **NVC** — normalized verbalized confidence.
- **SC** — semantic self-consistency across sampled answers.
- **DiNCo** — combination of NVC and self-consistency.
- **Sequence probability** — probability of the generated answer sequence.
- **Token probability** — length-normalized sequence probability.

A simple refusal-based baseline is also included in the additional analysis.

### Document truncation

The experiment uses four document fractions: 10%, 25%, 50%, and 100%.

Documents are truncated at the token level, while questions and reference answers remain unchanged.

Two evaluation criteria are considered:

- **Original evaluation:** answer correctness is assessed against the full document and reference answer.
- **Relaxed evaluation:** refusals under incomplete context are assumed to be justified. This provides a sensitivity analysis of the effect of refusal handling on confidence estimation.

Both evaluations use the same generated answers and confidence scores.
Each condition contains 80 questions.

### Evaluation metrics

- Accuracy
- Expected Calibration Error (ECE)
- Brier score
- AUROC
- AUPRC
- Selective accuracy
- Risk-coverage curves

Additional analysis includes performance by question type and paired bootstrap confidence intervals for AUROC differences at the 25% document fraction.

## Main findings

- With full documents, the model achieves 98.8% accuracy. Both Qwen-based judges agree on all 80 predictions.
- Under the original evaluation, accuracy decreases to 43.8% at 10% context, mainly due to refusals.
- DiNCo achieves the highest AUROC at 25% context (0.870), but does not consistently outperform the baselines.
- Under relaxed evaluation, accuracy reaches 98.8% across all document fractions, substantially changing the calibration results and method rankings.
- Qualitative error analysis shows that DiNCo can reduce overconfidence when alternative answers disagree, but may fail when the model consistently generates the same incorrect answer.

The results highlight the importance of distinguishing answer correctness, justified refusal, and task completion when evaluating confidence estimation in document QA.

## Limitations

- A relatively small dataset of 80 questions from 10 documents.
- A single answer-generation model.
- Model-based evaluation using judges from the same model family.
- Truncation is a simplified simulation of incomplete document context.
- Relaxed evaluation assumes that refusals under incomplete context are justified, without independently verifying evidence availability.
- The small number of remaining errors limits reliable AUROC comparisons.

## Reproducibility

The notebook supports both analysis of previously saved results and fresh model inference.

Set `recompute = False` to reproduce tables and figures from the saved experimental results without GPU inference.

Set `recompute = True` to rerun the experiment.

The original DiNCo implementation is available at:
https://github.com/victorwang37/dinco

AI assistance was used for code implementation, debugging, statistical analysis, and notebook refactoring. Representative prompts are documented in `prompts.md`.

## Submission setup

Start Jupyter in `04_team/C/` and open `document_qa_dinco_final.ipynb`. Keep
`results/dinco_C_results.zip` in its supplied location. `recompute = False`
loads the saved results and regenerates the offline analysis; no models or GPU
are needed. Install `requirements-analysis.txt` first. Fresh GPU inference
(`recompute = True`) additionally requires torch, transformers, accelerate,
sentencepiece, tqdm and PyMuPDF, model downloads, and the pinned official Git
revision named in the notebook. The original experiment settings remain in the
notebook. Only the saved-archive lookup path was adapted for this submission.
