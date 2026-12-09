# DiNCo in Practice

This folder contains the group materials for DiNCo_in_Practice.zip. The archive has the four items required by the project brief:

1. prompts.md - the English AI prompts, without responses.
2. 04_team/ - code, data, artefacts, evaluations, saved results, and analysis materials for A, B, C, and D.
3. DiNCo_in_Practice.pptx - the shared group presentation.
4. README.md - agreed individual contributions and reproduction notes.

## Individual contributions

| Member | Part | Contribution |
|---|---|---|
| Adelia Iakupova | A | TriviaQA reproduction, baselines, confidence-probe distillation, and evaluation. |
| Wentao Qian | B; group leader | Component ablations, calibrated gate and cascade analysis, equal-budget controls, cost and statistical analysis, team coordination, and submission integration. |
| Anna Iurchik | C | Document-QA dataset and annotation, transfer evaluation, context truncation, selective prediction, and refusal-label sensitivity. |
| Milena Kim | D | Independent annotation, agreement analysis, and misleading-document stress test. |

## Reproduction

Start with the member-specific instructions and scripts in 04_team/A/, B/, C/, and D/. B's reproduction steps are in 04_team/B/README.md; C's and D's notes are in their respective readme files. The package includes the saved study inputs and outputs needed to inspect the reported analyses. Model weights are not included. Individual ACL-format reports are submitted separately.

Download the exact model repositories used by the experiments from their official Hugging Face pages:

| Model | Use | Download |
|---|---|---|
| Qwen/Qwen3-4B-Instruct-2507 | Main answer model across the studies | [Model page](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) |
| MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | NLI confidence component | [Model page](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) |
| meta-llama/Llama-3.1-8B-Instruct | B's answer judge | [Model page](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) |
| Qwen/Qwen3-8B | Additional evaluator in A/C materials | [Model page](https://huggingface.co/Qwen/Qwen3-8B) |

Access to Llama 3.1 requires a Hugging Face account and agreement to Meta's model terms. Follow the access instructions on its model page.

Data and upstream implementation:

- TriviaQA, rc.nocontext configuration: [Dataset files](https://huggingface.co/datasets/mandarjoshi/trivia_qa/tree/main/rc.nocontext)
- Official DiNCo implementation: [GitHub repository](https://github.com/victorwang37/dinco)

Use the model identifiers and experiment settings recorded in each member's run configuration when reproducing saved results. The included code preserves the DiNCo algorithm; project-specific scripts provide data loading, evaluation, and analysis.
