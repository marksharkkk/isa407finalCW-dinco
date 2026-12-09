# AI assistance prompts

## Understanding and adapting DiNCo

- Explain how lexical_cleaning and get_normalized_verbalized_confidence work in the original implementation.
- Which parts of the TriviaQA implementation need to change for document QA?
- Review my P(true) prompt. Does it correctly handle unanswerable questions without access to the reference answer?

## Implementation

- Suggest a basic function for extracting text from PDFs using PyMuPDF.
- Provide a function skeleton for running an experiment with JSONL checkpoints and resuming completed examples.
- Write a helper function for calculating ECE with 15 equal-width bins.
- How can I calculate sequence probability and length-normalized token probability from model logits?
- Implement paired bootstrap confidence intervals for AUROC differences using NumPy and scikit-learn.
- How should I group examples with identical confidence scores when constructing a risk-coverage curve?

## Debugging

- Why does apply_chat_template return a BatchEncoding instead of a tensor? How should I access input IDs and attention masks?
- Fix the Float and Half dtype mismatch during indexed tensor assignment in my NLI function.
- Why is AUROC undefined when all predictions are correct?
- How can I rerun only the failed examples without losing the existing results?

## Experimental analysis

- Would truncating documents be a reasonable way to evaluate confidence estimation under incomplete context? What are the limitations?
- How can I check whether low confidence on unanswerable questions is related to the model's tendency to reject refusals?
- Suggest a simple regex-based confidence baseline based on whether the prediction is a refusal.
- How should I interpret the bootstrap confidence interval for the difference between two AUROC scores?

## Visualization and cleanup

- Write Matplotlib code for comparing AUROC and ECE across document fractions.
- Suggest a plot showing mean confidence and accuracy by question type.
- Review my notebook for redundant functions and diagnostic cells without changing the experimental methodology or saved results.
- Help me separate GPU inference from offline analysis so that the saved results and plots can be reproduced without running the models again.
- Help me to collect my prompts.