# Selected academic AI prompts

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

1. What do you mean by the question-type description not matching the actual data?
2. How does enhanced B connect to the other parts, and can it form one complete piece of work?
3. Should these experimental settings be the same in a complete collaborative project?
4. How would you evaluate the whole project and B?
5. Is B entirely negative? Does it have positive value within a limited scope?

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

Selected academic questions: 0
