# Document QA Dataset

This folder contains the Document QA dataset used in Part C of the project.

The dataset consists of 10 research papers and 80 questions (8 questions per document). It is designed to evaluate LLM performance on document-based question answering across different subject areas and question types.

## Folder structure

- `docs/` — original research papers in PDF format.
- `json.ipynb` — dataset annotations in JSON format, including questions, reference answers, evidence quotes, page numbers, question types, and answerability labels.

## Document selection

The selection aimed to ensure that:
- documents cover a variety of research domains rather than a single specialized field
- full-text papers are available, allowing answers to be verified against the original sources
- papers contain sufficiently detailed information, including specific facts, numerical results, tables, and methodological details
- documents provide opportunities to formulate both answerable and unanswerable questions

This diversity helps evaluate whether models can answer questions based on different types of research content rather than relying on knowledge from a single domain or document format.

## Question structure

Each document has 8 questions:
- 6 answerable questions, with reference answers and supporting evidence from the paper
- 2 unanswerable questions, for which the required information is not stated in the document

Questions are categorized by type:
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
