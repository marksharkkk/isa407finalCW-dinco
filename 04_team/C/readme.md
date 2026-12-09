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

To investigate confidence estimation under incomplete context, the experiment uses four document fractions: 10%, 25%, 50%, and 100%.

Documents are truncated at the token level, while questions and reference answers remain unchanged. Answer correctness is evaluated against the original task and full document context.

Each condition contains the same 80 questions, allowing direct comparison across document fractions.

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

Answer accuracy increases from 43.8% with 10% of the document to 98.8% with the complete document.

DiNCo achieves the highest AUROC at the 25% document fraction (0.870), but does not consistently outperform all other methods across different conditions.

Self-consistency and token probability are less effective at distinguishing correct answers from incorrect refusals under severe context truncation.

The results suggest that combining confidence signals can be beneficial when document context is incomplete.

## Limitations

- A relatively small dataset of 80 questions.
- A single answer-generation model.
- Model-based correctness evaluation.
- Truncation as a controlled simulation of incomplete document context.
- Limited reliability of AUROC for full documents due to the small number of incorrect answers.

## Reproducibility

The notebook supports both analysis of previously saved results and fresh model inference.

Set `recompute = False` to reproduce tables and figures from the saved experimental results without GPU inference.

Set `recompute = True` to rerun the experiment.

The original DiNCo implementation is available at:
https://github.com/victorwang37/dinco

AI assistance was used for code implementation, debugging, statistical analysis, and notebook refactoring. Representative prompts are documented in `prompts.md`.