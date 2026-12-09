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
18. Why do I need `model.eval()` and `requires_grad_(False)` for a frozen model?
19. How do I verify all parameters are frozen?
20. How do I get the last hidden state of the last real answer token from a single forward pass?
21. Why take the hidden state
22. How do I turn logits into token-level answer probability (log-softmax \+ gather)?
23. Why are logits for each answer token taken from the position *before* the token, not after?
24. How do I compute the mean probability over answer tokens
25. How does `beam_search` from the official repo work and what does it return
26. What does `lexical_cleaning` do and why is it needed?
27. How is `get_ptrue` computed and what is P(True) in practice?
28. How is `run_nli` run and what comes out (NLI probabilities for candidates)?
29. How is `get_normalized_verbalized_confidence` (NVC) computed?
30. How does `sample_generations` work and how is self-consistency derived from the samples?
31. How is `run_sc_nli` computed, and why is the final SC the fraction of pairs with entailment \> 0.9?
32. How does the judge prompt work, and why does it compare gold\_ans and cand\_ans?
33. Why does the judge use softmax over yes no tokens with a 0.5 threshold?
34. How is exact match computed over aliases/normalized\_aliases, and why track it alongside the judge?
35. How do I measure judge em agreement
36. Why is the judge only needed on test and not on the pool
37. How do I compute a Wilson confidence interval for accuracy
38. How do I compute ECE by hand and verify it matches `eval_metrics.get_ece`?
39. How do I compute the Brier score, and why is it a "proper scoring rule"
40. How do I compute selective accuracy at 60% and 80% coverage?
41. How do I compute AURC and how do I interpret it
42. How do I bootstrap confidence intervals for the metrics?
43. How do I compare methods statistically
44. How do I train a linear/MLP probe on hidden states with teacher labels as targets?
45. Which loss should I use: MSE, BCE, Huber? Which is best for \[0,1\] labels?
46. How do I split train/dev/test correctly so the probe never sees test?
47. How do I prevent probe overfitting (weight decay, early stopping, dropout)?
48. How do I evaluate the probe with the same metrics (ECE, Brier, AUROC, AURC)?
49. How do I compare probe vs teacher vs token\_prob on selective accuracy?
50. What's the cost of a single-forward-pass probe in time/FLOPs relative to the teacher?
51. How do I count "logical sequence evaluations" instead of Python calls?
52. How do I estimate tokens for beam, P true prompts, samples, and SC pairs?
53. Why separate "probe training cost" from "probe inference cost"?
54. Why does the DiNCo teacher give the best ECE/Brier but not always the best AUROC/AURC
55. Why can token\_prob have high AUPRC but poor ECE
56. How do I interpret cases where verbalized confidence is high but the answer is wrong
57. What does a typical failure case look like
58. What are the limitations of the experiment
59. How do I check that the distillation probe didn't just learn answer length or frequency artifacts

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
4. How can I calculate sequence probability and length-normalized token probability from model logits?
5. How should I group examples with identical confidence scores when constructing a risk-coverage curve?
6. Why is AUROC undefined when all predictions are correct?
7. Would truncating documents be a reasonable way to evaluate confidence estimation under incomplete context? What are the limitations?
8. How can I check whether low confidence on unanswerable questions is related to the model's tendency to reject refusals?
9. How should I interpret the bootstrap confidence interval for the difference between two AUROC scores?

## D: Milena Kim

Tool: Claude Code (Claude Opus 5.5)
