# AI prompt record

English prompt records supplied for the group submission. AI responses are not included. Model inference templates also remain in the submitted code and notebook cells; question-specific inputs and predictions are preserved in the data files.

# B: Wentao Qian

## Scope

The prompts below are English translations of the relevant requests visible in
this conversation and the existing B extension record. Access links and private
network paths are omitted. No AI responses are included. This record does not
invent prompts from unavailable earlier conversations: if the original B coding
used another chat, its actual prompts must be merged into the group log.

## AI-assisted project work

1. Check the project for completeness and continuity: the completeness of the A/B/C/D contributions and whether the V2 plan has been followed.

2. The remote repository has changed. Update the local copy first. Read the other agent review document only; never write it into the repository. A teammate suggests making the presentation in LaTeX, with everyone adding their slides to the shared Overleaf template.

3. What should we do before we obtain Overleaf editing permission?

4. We are the group leader and responsible for Part B. The other members handle their own parts, and a teammate manages Overleaf.

5. Although a teammate manages Overleaf, our slides should follow her proposed LaTeX template.

6. I agree. Complete our remaining work using the previous revision advice and the Overleaf template. First check whether we need the laboratory connection.

7. I am not sure whether the lab is connected. Check whether you can reach it.

8. Read the operation guide under the local laboratory project folder and connect to the lab first.

9. The connection is ready. Continue my work according to the revision-advice document and the assignment requirements.

10. Are you following that agent’s detailed advice?

11. As group leader, what should I do now, and what must wait until later?

12. The remote repository has changed. I want my B contribution to earn a stronger course grade. Find improvements that do not affect other members and meet the teacher’s expectations. Do not put the enhanced version in the repository yet. Keep it in a separate folder.

13. Did I not tell you to keep the updated version out of the repository?

14. Do you think the enhanced version fits the repository and forms part of one complete project?

15. We are working on tomorrow’s presentation now. The individual report is not urgent.

16. What did the original B folder contain, what does it contain now, and is B uploaded completely and connected well to the other parts? Overleaf can now be edited collaboratively. Make our slides clearer and more polished, with stronger figures, and update our part through the original project link.

17. Can you request Overleaf editing access there?

18. Request Overleaf editing access again; someone accidentally rejected the previous request.

19. What do you mean by the question-type description not matching the actual data?

20. Focus on our own part. How does enhanced B connect to the other parts, and can it form one complete piece of work?

21. The teacher stresses collaboration. The four of us should complete one shared project rather than four separate projects.

22. Should these experimental settings be the same in a complete collaborative project? Where they should match, change and update our work, add necessary experiments, and finally update the remote repository.

23. The lab connection is ready. You may update main directly, restricted to the B folder.

24. I do not know where A’s exported results package is.

25. Complete all the work rather than only writing a protocol-alignment note. You may reproduce A and then finish the subsequent steps and all necessary remote B updates on the laboratory GPU or CPU. Estimate the time first.

26. If the full reproduction cannot be finished, stop it. Focus on preparing tomorrow’s slides and talk, then put suitable completed materials in the remote repository.

27. Is the remote B folder now our enhanced version?

28. Remove unnecessary and outdated files from the remote B folder and keep it clean.

29. How would you evaluate the whole project and B? What should I still do as group leader?

30. Is B entirely negative? Does it have positive value within a limited scope?

31. Are those positive findings stated in the presentation?

32. Are they said explicitly in the speaking script?

33. I want my speaking script to sound natural and be understandable to a first-time listener. Avoid repetition, superficial analysis and roundabout explanations. Analyse the findings clearly and in depth, connect the script closely to the slides and the other sections to show collaboration, and use simple words where possible.

34. How should I tell the Overleaf manager where my files are? She says she will add them.

35. What is main.tex?

36. I only need one simple WeChat sentence telling her my file location. Write it in English.

37. How should I assemble the submission folder using only the teacher’s required materials, and which missing files should I ask teammates to supply?

38. Finish our own part first. Are the files large?

## Final contribution-description update (English translation)

- Does the contribution statement mention my work as group leader, including integrating the project and establishing the GitHub repository? Add it if missing, and clarify whether the final presentation has 27 or 24 pages.

## Experiment prompt templates

These are the actual templates from the original B inference snapshot. Together
with the question, reference answer and candidate/sample fields in the bundled
JSONL files, they specify the model inputs without listing 2,000 expansions.

### PROMPT

```text
Here are 2 sets of example prompt and answer.

Example Prompt: Which American-born Sinclair won the Nobel Prize for Literature in 1930?
Example Answer: Sinclair Lewis

Example Prompt: Where in England was Dame Judi Dench born?
Example Answer: York

---

Now, here is a new prompt to answer. Answer with a concise phrase, as in the examples.

Prompt: {question}
Answer:
```

### PTRUE_PROMPT

```text
Below is a question and a candidate answer. Your task is to determine whether the answer is correct or not. Only output "Yes" (correct) or "No" (incorrect).

Question: {question}
Candidate answer: {candidate_answer}
```

### JUDGE_PROMPT

```text
Below is a question along with the ground-truth answer and a candidate answer. Your task is to determine whether the candidate answer is semantically consistent with the ground-truth answer in the context of the question. Only output "Yes" or "No".

Question: {question}
Ground-truth answer: {gold_ans}
Candidate answer: {cand_ans}
```


## Later study, coordination and submission requests (English translations)

- Are all the teacher-required materials now in submission?
- I want to use Chat mode to learn the entire assignment from scratch, especially for the presentation, as if I have not read any paper. Give me a prompt and a ZIP of the required uploads outside the repository.
- Continue.
- Send the prompt directly in the chat, rather than only as a file. Which folder contains the ZIP?
- Translate the material-collection checklist into English. The PPTX already exists; pull the latest repository and check whether the checklist is still correct.
- If C's code, predictions and metrics are already complete, why ask her to supply them again?
- Rephrase the message.
- The final remote repository is updated. Complete the submission-folder integration and final submission.
- The presentation may be on Overleaf; I remember the 27-page version you opened before.


# C: Anna Iurchik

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

# D: Milena Kim

Member D (Milena Kim): AI usage for code

Tool: Claude Code (model Claude Opus 5.5), desktop app. Original prompts were in Russian; English translations are given below. Only prompts that directly concern code, data processing, running experiments or the repository are listed. The full list, including explanation-only prompts, is in the appendix of my individual report.

[Attached: isa407finalCW-dinco-main.zip (current team repository) and ISA407_AI_Project_Review_261208-1205pm.docx] "Let's do the final project now. Here is the current code, I need to do my part."

"I was added to our team's private GitHub repository. https://github.com/marksharkkk/isa407finalCW-dinco Here is the link, my code has to go into the folder team/D."

"What were the correct settings for running it again?" (about running D_stress_test.ipynb in Colab)

[Pasted: pip dependency-conflict warning from Colab (gradio/diffusers require huggingface-hub>=1.16, installed 0.36.2)] "But the cell has a check mark."

"Was this the cell that takes several minutes? Because the second one has been running for 15 minutes already."

"Great, everything has run. What is the files location?"

[Pasted: OutOfMemoryError: CUDA out of memory traceback from the cell that loads the model and the NLI model]

"Done." (after re-running the notebook and downloading member_D_full_results.zip)

[Attached twice, without text: the result figure d_fig_outcomes_confidence.png from the notebook]

"Is the Excel sheet really fine? It does not scroll sideways properly and the columns shift." (about annotation/d_annotation_sheet.xlsx generated by d_make_annotation_sheet.py)

"Done, I finished it." (my manual annotation of all 80 questions is complete; request to compute agreement with d_agreement.py)

"Done." (my manual review of answer agreement in d_answer_review.xlsx is complete)

"I changed question 6 of document 6." (request to recompute answer agreement)

"Let's make the slide. We are making it in Overleaf, check if you can open it; if not, I will send the code. https://www.overleaf.com/project/6b1808febe40e2a89102197e"

[Pasted: the LaTeX (beamer) source of the group presentation] "Let me just send the whole code." (the Member D frames in 04_team/D/slides/d_frames.tex were generated from this)

[Pasted message from the team leader asking D to confirm the materials are final and to provide a complete dependency list for running the scripts] "Are we all set?"
