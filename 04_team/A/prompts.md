# **AI Usage Log — Member A**

Adelia Iakupova

**AI Tool:** GPT-6.2 Sol 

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
17. How should I normalize questions and answers   
18. Why take test from the TriviaQA validation split and the pool from train?  
19. How do I save a split manifest (`split_manifest.json`) for reproducibility?  
20. Why do I need `model.eval()` and `requires_grad_(False)` for a frozen model?  
23. How do I verify all parameters are frozen?  
24. Evaluate my code  
25. How do I load the DeBERTa-v3 NLI model and confirm id2label matches entailment/contradiction?  
26. How do I get the token ids for `"Yes"`/`"No"` and check they aren't unk?  
27. How do I correctly apply the chat template with `enable_thinking=False` and `add_generation_prompt=True`?  
28. How do I build a cache key via sha256 over the config (models, revisions, seed, hyperparameters)?  
29. How do I organize a resume-safe on-disk cache via `.npz` and `os.replace`  
30. How do I get the last hidden state of the last real answer token from a single forward pass?  
31. Why take the hidden state   
32. How do I turn logits into token-level answer probability (log-softmax \+ gather)?  
33. Why are logits for each answer token taken from the position *before* the token, not after?  
34. How do I compute the mean probability over answer tokens  
35. How do I handle `attention_mask` correctly when concatenating prompt and answer?  
37. How does `beam_search` from the official repo work and what does it return  
38. What does `lexical_cleaning` do and why is it needed?  
39. How is `get_ptrue` computed and what is P(True) in practice?  
40. How is `run_nli` run and what comes out (NLI probabilities for candidates)?  
41. How is `get_normalized_verbalized_confidence` (NVC) computed?  
42. How does `sample_generations` work and how is self-consistency derived from the samples?  
43. How is `run_sc_nli` computed, and why is the final SC the fraction of pairs with entailment \> 0.9?  
44. How do I build `per_example_seed` for reproducible sampling after resume?  
46. How does the judge prompt work, and why does it compare gold\_ans and cand\_ans?  
47. Why does the judge use softmax over yes no tokens with a 0.5 threshold?  
48. How is exact match computed over aliases/normalized\_aliases, and why track it alongside the judge?  
49. How do I measure judge em agreement  
50. Why is the judge only needed on test and not on the pool  
51. How do I compute a Wilson confidence interval for accuracy  
51. How do I compute ECE by hand and verify it matches `eval_metrics.get_ece`?  
52. Evaluate my code  
53. How do I compute the Brier score, and why is it a "proper scoring rule"  
54. How do I compute selective accuracy at 60% and 80% coverage?  
55. How do I compute AURC and how do I interpret it  
56. How do I plot reliability diagrams for several methods on one figure?  
57. How do I bootstrap confidence intervals for the metrics?  
58. How do I compare methods statistically   
59. How do I train a linear/MLP probe on hidden states with teacher labels as targets?  
60. Which loss should I use: MSE, BCE, Huber? Which is best for \[0,1\] labels?  
61. How do I split train/dev/test correctly so the probe never sees test?  
62. How do I prevent probe overfitting (weight decay, early stopping, dropout)?  
63. How do I evaluate the probe with the same metrics (ECE, Brier, AUROC, AURC)?  
64. How do I compare probe vs teacher vs token\_prob on selective accuracy?  
65. What's the cost of a single-forward-pass probe in time/FLOPs relative to the teacher?  
66. How do I count "logical sequence evaluations" instead of Python calls?  
67. How do I estimate tokens for beam, P true prompts, samples, and SC pairs?  
68. How do I time each stage via `torch.cuda.synchronize()` and `perf_counter`?  
69. How do I compare teacher\_extra\_llm\_sequences against the feature-only cost?  
70. Why separate "probe training cost" from "probe inference cost"?  
71. How do I pin the upstream repo commit and check it out via `git checkout --detach`?  
72. Evaluate my code  
73. How do I patch model loading in the official code via `unittest.mock.patch` to avoid re-downloading?  
74. How do I organize `MODE=smoke/full` for fast debugging and full runs?  
75. How do I log `run_config.json` and `split_manifest.json` alongside the results?  
76. How do I save `test_teacher.jsonl` for downstream analysis  
77. How do I checkpoint per example and resume after a crash  
78. How do I assert all values are finite and in \[0,1\] (`np.isfinite`, assert)  
79. How do I avoid the deprecated `torch_dtype` → `dtype` issue?  
80. How do I handle dependency conflicts in Colab?  
80. Why does the DiNCo teacher give the best ECE/Brier but not always the best AUROC/AURC  
81. Evaluate my code  
82. Why can token\_prob have high AUPRC but poor ECE  
83. How do I interpret cases where verbalized confidence is high but the answer is wrong  
84. What does a typical failure case look like  
85. What are the limitations of the experiment  
86. How do I check that the distillation probe didn't just learn answer length or frequency artifacts  
87. Add comments to my code

