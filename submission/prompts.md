# Academic AI Prompts

## A: Adelia Iakupova

Tool: GPT-6.2 Sol

1. What is llm confidence calibration and why does it matter? Explain in simple terms.
2. What is selective prediction
3. What are ece, brier score, auroc, aurpc, and aurc? How are they computed and what does each capture?
4. What's the difference between auroc and aurpc, and why look at both for calibration?
5. What is expected calibration error with binning, and how do you choose the number of bins?
6. What is a reliability diagram and how do I read one?
7. What's the difference between verbalized confidence, token probability, and self-consistency?
8. What is NLI-based confidence and why are entailment contradiction used to score answers?
9. What is DiNCo? Briefly what problem does it solve and what's the core idea?
10. What components make up the DiNCo teacher signal
11. What other LLM calibration methods exist besides DiNCo?
12. How does P(True) differ from ordinary token probability and from verbalized confidence?
13. What is self-consistency sampling and how do you turn it into a probability?
14. How does NLI entailment work for scoring candidate answers against references?
15. What alternatives to distillation exist
16. How should I normalize questions and answers
17. Why take test from the TriviaQA validation split and the pool from train?
18. How do I save a split manifest (`split_manifest.json`) for reproducibility?
19. Why do I need `model.eval()` and `requires_grad_(False)` for a frozen model?
20. How do I verify all parameters are frozen?
21. Evaluate my code
22. How do I load the DeBERTa-v3 NLI model and confirm id2label matches entailment/contradiction?
23. How do I get the token ids for `"Yes"`/`"No"` and check they aren't unk?
24. How do I correctly apply the chat template with `enable_thinking=False` and `add_generation_prompt=True`?
25. How do I build a cache key via sha256 over the config (models, revisions, seed, hyperparameters)?
26. How do I organize a resume-safe on-disk cache via `.npz` and `os.replace`
27. How do I get the last hidden state of the last real answer token from a single forward pass?
28. Why take the hidden state
29. How do I turn logits into token-level answer probability (log-softmax \+ gather)?
30. Why are logits for each answer token taken from the position *before* the token, not after?
31. How do I compute the mean probability over answer tokens
32. How do I handle `attention_mask` correctly when concatenating prompt and answer?
33. How does `beam_search` from the official repo work and what does it return
34. What does `lexical_cleaning` do and why is it needed?
35. How is `get_ptrue` computed and what is P(True) in practice?
36. How is `run_nli` run and what comes out (NLI probabilities for candidates)?
37. How is `get_normalized_verbalized_confidence` (NVC) computed?
38. How does `sample_generations` work and how is self-consistency derived from the samples?
39. How is `run_sc_nli` computed, and why is the final SC the fraction of pairs with entailment \> 0.9?
40. How do I build `per_example_seed` for reproducible sampling after resume?
41. How does the judge prompt work, and why does it compare gold\_ans and cand\_ans?
42. Why does the judge use softmax over yes no tokens with a 0.5 threshold?
43. How is exact match computed over aliases/normalized\_aliases, and why track it alongside the judge?
44. How do I measure judge em agreement
45. Why is the judge only needed on test and not on the pool
46. How do I compute a Wilson confidence interval for accuracy
47. How do I compute ECE by hand and verify it matches `eval_metrics.get_ece`?
48. Evaluate my code
49. How do I compute the Brier score, and why is it a "proper scoring rule"
50. How do I compute selective accuracy at 60% and 80% coverage?
51. How do I compute AURC and how do I interpret it
52. How do I plot reliability diagrams for several methods on one figure?
53. How do I bootstrap confidence intervals for the metrics?
54. How do I compare methods statistically
55. How do I train a linear/MLP probe on hidden states with teacher labels as targets?
56. Which loss should I use: MSE, BCE, Huber? Which is best for \[0,1\] labels?
57. How do I split train/dev/test correctly so the probe never sees test?
58. How do I prevent probe overfitting (weight decay, early stopping, dropout)?
59. How do I evaluate the probe with the same metrics (ECE, Brier, AUROC, AURC)?
60. How do I compare probe vs teacher vs token\_prob on selective accuracy?
61. What's the cost of a single-forward-pass probe in time/FLOPs relative to the teacher?
62. How do I count "logical sequence evaluations" instead of Python calls?
63. How do I estimate tokens for beam, P true prompts, samples, and SC pairs?
64. How do I time each stage via `torch.cuda.synchronize()` and `perf_counter`?
65. How do I compare teacher\_extra\_llm\_sequences against the feature-only cost?
66. Why separate "probe training cost" from "probe inference cost"?
67. How do I pin the upstream repo commit and check it out via `git checkout --detach`?
68. Evaluate my code
69. How do I patch model loading in the official code via `unittest.mock.patch` to avoid re-downloading?
70. How do I organize `MODE=smoke/full` for fast debugging and full runs?
71. How do I log `run_config.json` and `split_manifest.json` alongside the results?
72. How do I save `test_teacher.jsonl` for downstream analysis
73. How do I checkpoint per example and resume after a crash
74. How do I assert all values are finite and in \[0,1\] (`np.isfinite`, assert)
75. How do I avoid the deprecated `torch_dtype` → `dtype` issue?
76. How do I handle dependency conflicts in Colab?
77. Why does the DiNCo teacher give the best ECE/Brier but not always the best AUROC/AURC
78. Evaluate my code
79. Why can token\_prob have high AUPRC but poor ECE
80. How do I interpret cases where verbalized confidence is high but the answer is wrong
81. What does a typical failure case look like
82. What are the limitations of the experiment
83. How do I check that the distillation probe didn't just learn answer length or frequency artifacts
84. Add comments to my code

## B: Wentao Qian

The Part B prompts below are translated into English from the original Chinese requests. Repeated iterations of the same request are consolidated.
Part B uses the English TriviaQA rc.nocontext benchmark; no non-English evaluation inputs were used.

Tool for prompts 1–54: Trae (agentic coding assistant used in the IDE).

1. Read the V2 proposal and explain exactly what Part B is responsible for, including the core ablations and the cascade extension.
2. List the deliverables Part B must produce for the group report: tables, figure, code, and reproduction notes.
3. Explain how Part B depends on the official DiNCo pipeline outputs, and which files are required.
4. Check the teacher's submission requirements and list what Part B must add to prompts.md, the reproducibility package, the slides, and README.md.
5. Read the official DiNCo code and identify where beam search, P(true), NLI, NVC, self-consistency, and the final confidence are computed.
6. List every file the official pipeline saves, including the exact tensor shapes and filenames.
7. Check whether the official code saves self-consistency confidences, and if not, explain how to recompute them from the saved arrays.
8. Compare the paper's ablation setup with the official implementation, especially the number of candidates and the NLI on/off switch.
9. Explain what part of the NVC formula the NLI weighting changes, and what a post-hoc ablation can and cannot test.
10. Write b_ablation.py to read ptrues.pth, nlis.pth, and judge-probs.pt, recompute NVC for k=1,3,4 and NLI on/off, and output ECE, Brier, AUROC, AUPRC, selective accuracy, and risk-coverage AUC.
11. Write b_analysis.py to compute Verbalized, self-consistency, NVC, DiNCo, and token-prob confidence from the official outputs, with a cascade threshold table.
12. Add a --demo mode to both scripts so they can run on synthetic NumPy arrays without PyTorch or real model outputs.
13. Fix the NumPy 2.x incompatibilities: replace swapdims with swapaxes and np.trapz with np.trapezoid.
14. Remove the scikit-learn dependency from b_analysis.py and implement AUROC and AUPRC manually.
15. Delay the PyTorch import so the demo mode runs without torch installed.
16. Add a cost model that counts generation calls per question and reports calls saved relative to full DiNCo.
17. Check the cascade cost formula: the beam-search stage is shared between the cheap gate and full DiNCo, so do not count it twice.
18. Add CallsPerQuestion to the metrics table instead of leaving it as NaN.
19. Design a calibrated cheap gate using token-prob, beam margin, main-answer P(true), and answer length; fit it with logistic regression and isotonic calibration.
20. Implement five-fold cross-fitting so each question's gate prediction comes from a model that did not see that question.
21. Add a forced-share cascade curve from 0% to 100% escalation, with thresholds chosen on the training fold only.
22. Write a stability check over ten 50/50 stratified splits and report paired t-tests against calibrated DiNCo.
23. Design a strict held-out protocol: use the existing validation 1000 questions as dev and a disjoint 1000-question sample from the TriviaQA training split as test; do not touch test during feature or threshold selection.
24. Write b_gate_validate.py to fit all gates and calibrators on dev, evaluate test once, and report bootstrap confidence intervals and paired bootstrap differences.
25. Add a label-count learning curve from 25 to 1000 dev labels, comparing the gate with DiNCo calibrated on the same number of labels.
26. Add a feature ablation that compares the cheap gate with and without P(true), and with NVC, SC, and NVC+SC added.
27. Add a gold-alias label check using normalized exact match against TriviaQA aliases, and compare gate and DiNCo under alias labels.
28. Check whether the earlier positive result survives the independent test; if it does not, report the negative result rather than changing the test split.
29. Run the official DiNCo pipeline on the lab GPU with Qwen3-4B-Instruct-2507 and Llama-3.1-8B-Instruct as judge.
30. Create exact 1000-question dev and test subsets with seed 17, save them as Parquet and JSONL, and record the selection manifest.
31. Fix the NFS No locks available error when loading Hugging Face datasets; use a local Parquet loader with pyarrow instead of the datasets cache.
32. Fix the Transformers 4.51 error unexpected keyword argument dtype by using torch_dtype.
33. Fix the virtual environment after renaming the run directory: the pip shebang still points to the old path; use python -m pip.
34. Rename the remote run directory and helper scripts so they contain no isa407 string; keep names content-related.
35. Copy the raw result CSVs and official artefacts back to the local deliverables folder and verify them.
36. Create a cost-calibration Pareto figure with dev and held-out test panels, ECE on the y-axis, generation calls on the x-axis, and full DiNCo marked.
37. Write the English Part B report section with the main results table, ablation table, held-out test table, learning curve, alias check, cascade table, limitations, and reproduction commands.
38. Write the figure caption and explain that the calls axis counts generation calls only, not P(true) forward passes or NLI calls.
39. Draft the Part B slides: questions, protocol, ablation, held-out test, Pareto figure, and takeaways.
40. Write the README for the Part B reproducibility package, including environment, models, data subsets, commands, expected outputs, and deviations from V2.
41. Create a table-verification script that compares curated report tables with the raw result CSVs within rounding tolerance.
42. Write the English-only AI usage log for Part B; record prompts, not responses, and state that no non-English evaluation inputs were used.
43. Explain whether the cheap-gate result is scientifically plausible, and what the essential mechanism is.
44. Assess whether training and evaluating the gate on the same dataset with cross-fitting counts as leakage or cheating; list what would make it a fair comparison.
45. Check whether the B claim is strong enough for a main-conference paper; if not, list the missing evidence.
46. Review the B code and report for overclaiming; make sure the negative result is stated explicitly.
47. List the remaining B deliverables for the group submission and prioritise them before the deadline.
48. Keep all repository-facing documents and code comments in English; keep the personal work log in Chinese.
49. Do not modify the official DiNCo algorithm; limit changes to command-line arguments, data loading, dtype compatibility, and result paths.
50. Do not include model weights, SSH keys, passwords, or lab-internal paths in the submission package.
51. Explain how to coordinate with the other group members and ask for concrete deliverables and dates instead of vague progress updates.
52. Draft a short group message that summarises the Part B status, asks A/C/D for their artefacts, and sets a scope-freeze date.
53. Map the teacher's submission requirements to the Part B files: prompts.md, reproducibility materials, slides, and README.
54. Check that the Part B submission package contains no model weights, credentials, or internal lab paths.

55. What does it mean when the question types in the plan don't match the questions we actually collected?
56. How do B's results fit with A, C, and D? Can I explain the whole project as one connected story?
57. Do all four parts need exactly the same experimental settings before we can compare them? Which differences do I need to call out?
58. Looking across the project, what is finished, and where does the hand-off between parts still feel unclear?
59. If the cascade result is negative, what useful finding can we still claim without overselling it?

Tool for prompts 60–69: OpenAI Codex (GPT-6 Luna).

60. Review whether the current uploads from A, B, C, and D cover their responsibilities in the V2 proposal. For each research question, identify the supporting files, sample sizes, results, and remaining evidence.
61. Trace how RQ1 through RQ5 connect into one research narrative. Which datasets, question IDs, models, correctness labels, and confidence scores link the studies, and where should the report make a transition explicit?
62. Check whether A, B, C, and D can be compared fairly. Look at the answer models, judges, datasets and splits, sample sizes, label sources, calibration procedures, cost units, metric definitions, and how tied confidence scores are handled. Which results need separate tables?
63. Match C's 80 document-QA question IDs to D's annotations and paired stress-test results. Check the coverage and pairing, then explain the difference between answer correctness against the underlying facts and faithfulness to the passage.
64. What do C's RQ4 results on the 80-question set show at 10%, 25%, 50%, and 100% document context? How do calibration and selective prediction vary by context fraction and question type, and how do the label definitions affect the conclusion?
65. What does D's paired misleading-document experiment support? Summarise planted-fact adoption and confidence changes with uncertainty intervals, and explain how excerpt contexts and text edits limit the claim.
66. Which of D's categorical annotation labels should use Cohen's kappa? How should we report answer agreement, page agreement, disagreements, and adjudication?
67. Are ECE, Brier, AUROC, AUPRC, selective accuracy, risk-coverage, and AURC defined and computed consistently across the project? Which differences in labels, bins, ties, or aggregation affect comparisons?
68. Help me outline a report that connects reproduction, probe distillation, ablation and cascade, document-QA transfer, and misleading-document robustness. Keep each study's sample, label source, main finding, and limitation clear.
69. Does the group archive contain the required English prompts file, reproducibility materials, contribution summary, README, and shared presentation deck?

Tool for prompts 70–89: OpenAI Codex.

70. What does calibration mean in our project, and how is it different from accuracy?
71. What do ECE, Brier, AUROC, AUPRC, selective accuracy, risk-coverage, and AURC each tell me? Which direction is better for each one?
72. Why did we use 15 bins for ECE? How much can the answer change if I use a different number?
73. What are NVC, P(True), NLI confidence, and self-consistency actually measuring?
74. In the ablation, does k mean distractors or the total number of candidate answers? How should I describe the table?
75. What does switching NLI on and off tell us, and what does it not prove?
76. Why can't we say one distractor count is universally best from these results?
77. How did we keep the dev set and test set apart? Which choices were made using dev labels?
78. Did anything from the test results influence the gate or calibrator before final evaluation? Can you trace it from the saved files?
79. How can the cheap gate match DiNCo on Brier and AUROC but still have worse ECE?
80. What is the difference between being good at ranking answers and being calibrated? Can you give me a simple example?
81. Is counting model calls enough to say the cascade is cheaper? What cost details are missing?
82. What does the equal-budget control compare? Does using the same number of calls mean the same compute or latency?
83. Why do some B files contain duplicate question IDs? How does grouping them in the bootstrap change the uncertainty?
84. What exactly does our paired, question-cluster bootstrap interval tell us? How should I explain the interval and p-value?
85. When several answers have the same confidence, how does each evaluation script build the risk-coverage curve? Could the tie rule change the result?
86. Why did we check ECE with different numbers of bins? What would count as a stable conclusion?
87. What does B's Llama judge label, and how could judge errors affect the calibration numbers?
88. Why shouldn't I compare A's ECE and B's ECE as a direct before-and-after result when the answer model is the same?
89. If I summarize the whole project in one paragraph, which findings belong together and which caveats must stay attached?

## C: Anna Iurchik

1. Explain how lexical_cleaning and get_normalized_verbalized_confidence work in the original implementation.
2. Which parts of the TriviaQA implementation need to change for document QA?
3. Review my P(true) prompt. Does it correctly handle unanswerable questions without access to the reference answer?
4. Suggest a basic function for extracting text from PDFs using PyMuPDF.
5. Provide a function skeleton for running an experiment with JSONL checkpoints and resuming completed examples.
6. Write a helper function for calculating ECE with 15 equal-width bins.
7. How can I calculate sequence probability and length-normalized token probability from model logits?
8. Implement paired bootstrap confidence intervals for AUROC differences using NumPy and scikit-learn.
9. How should I group examples with identical confidence scores when constructing a risk-coverage curve?
10. Why does apply_chat_template return a BatchEncoding instead of a tensor? How should I access input IDs and attention masks?
11. Fix the Float and Half dtype mismatch during indexed tensor assignment in my NLI function.
12. Why is AUROC undefined when all predictions are correct?
13. How can I rerun only the failed examples without losing the existing results?
14. Would truncating documents be a reasonable way to evaluate confidence estimation under incomplete context? What are the limitations?
15. How can I check whether low confidence on unanswerable questions is related to the model's tendency to reject refusals?
16. Suggest a simple regex-based confidence baseline based on whether the prediction is a refusal.
17. How should I interpret the bootstrap confidence interval for the difference between two AUROC scores?
18. Write Matplotlib code for comparing AUROC and ECE across document fractions.
19. Suggest a plot showing mean confidence and accuracy by question type.
20. Review my notebook for redundant functions and diagnostic cells without changing the experimental methodology or saved results.
21. Help me separate GPU inference from offline analysis so that the saved results and plots can be reproduced without running the models again.
22. Help me to collect my prompts.
23. Review the assignment requirements and suggest a structure for my individual report that follows the ACL template and assessment criteria.
24. Analyze the model's responses to full and shortened documents, distinguishing refusals from incorrect factual answers.
25. Identify the limitations of document truncation and suggest a more controlled experimental design for future work.
26. Check whether calibration results from different parts of the project are directly comparable given differences in datasets, judges, and evaluation procedures.
27. Find relevant academic references on confidence calibration, abstention, and question answering with incomplete context.
28. Review the report for unsupported conclusions, methodological inconsistencies, undefined terminology, and unnecessary repetition.
29. Translate my report from Russian into clear academic English without introducing new claims.
30. Improve the LaTeX layout, table captions, cross-references, and overall readability while following the ACL template.
Tool: ChatGPT. Prompts originally written in Russian have been translated into English. Repeated requests have been consolidated.

## D: Milena Kim

Tool: Claude Code (model Claude Opus 5.5), desktop app. Original prompts were in Russian; English translations are given below. Only prompts that directly concern code, data processing, running experiments or the repository are listed. The full list, including explanation-only prompts, is in the appendix of my individual report.

1. [Attached: isa407finalCW-dinco-main.zip (current team repository) and ISA407_AI_Project_Review_261208-1205pm.docx] "Let's do the final project now. Here is the current code, I need to do my part."
2. "I was added to our team's private GitHub repository. https://github.com/marksharkkk/isa407finalCW-dinco Here is the link, my code has to go into the folder team/D."
3. "What were the correct settings for running it again?" (about running D_stress_test.ipynb in Colab)
4. [Pasted: pip dependency-conflict warning from Colab (gradio/diffusers require huggingface-hub>=1.16, installed 0.36.2)] "But the cell has a check mark."
5. "Was this the cell that takes several minutes? Because the second one has been running for 15 minutes already."
6. "Great, everything has run. What is the files location?"
7. [Pasted: OutOfMemoryError: CUDA out of memory traceback from the cell that loads the model and the NLI model]
8. "Done." (after re-running the notebook and downloading member_D_full_results.zip)
9. [Attached twice, without text: the result figure d_fig_outcomes_confidence.png from the notebook]
10. "Is the Excel sheet really fine? It does not scroll sideways properly and the columns shift." (about annotation/d_annotation_sheet.xlsx generated by d_make_annotation_sheet.py)
11. "Done, I finished it." (my manual annotation of all 80 questions is complete; request to compute agreement with d_agreement.py)
12. "Done." (my manual review of answer agreement in d_answer_review.xlsx is complete)
13. "I changed question 6 of document 6." (request to recompute answer agreement)
14. "Let's make the slide. We are making it in Overleaf, check if you can open it; if not, I will send the code. https://www.overleaf.com/project/6b1808febe40e2a89102197e"
15. [Pasted: the LaTeX (beamer) source of the group presentation] "Let me just send the whole code." (the Member D frames in 04_team/D/slides/d_frames.tex were generated from this)
16. [Pasted message from the team leader asking D to confirm the materials are final and to provide a complete dependency list for running the scripts] "Are we all set?"
