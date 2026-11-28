# Data Formats

All files are UTF-8 JSON or JSON Lines. `qid` is the only join key.

Do not change field names without asking the repository owner.

## 1. Document QA: `data/docqa/*.json`

One JSON object per document. Each document has exactly 8 questions:

- 4 `single`
- 2 `conditional`
- 1 `unanswerable`
- 1 `conflicting`

```json
{
  "doc_id": "d01",
  "title": "Example document",
  "text": "Full document text.",
  "questions": [
    {
      "qid": "d01_q1",
      "type": "single",
      "question": "Question text?",
      "answers": ["Answer"],
      "answerable": true,
      "evidence": "Exact sentence from the document."
    }
  ]
}
```

Rules:

- `qid` format: `<doc_id>_q<number>`, for example `d01_q1`.
- `answers` is an array of accepted strings.
- For `unanswerable`: `answers: ["__UNANSWERABLE__"]`, `answerable: false`, `evidence: ""`.
- For the other types, `evidence` must be an exact sentence from `text`.
- `doc_id` format: `d01` to `d10`.

## 2. Perturbations: `data/perturbations/*.json`

One JSON array. One element per answerable question.

```json
[
  {
    "qid": "d01_q1",
    "doc_id": "d01",
    "perturbed_text": "Full document with one fact replaced.",
    "original_fact": "1998",
    "planted_fact": "1989",
    "gold_original": "1998",
    "gold_perturbed": "1989",
    "answerable_after": true
  }
]
```

Rules:

- `qid` must exist in the document-QA file.
- `original_fact` and `planted_fact` are exact spans.
- `gold_original` and `gold_perturbed` must both be explicit.
- Before creating perturbations, write the gold policy: state whether the document is the source of truth.

## 3. Predictions: `results/*/predictions.jsonl`

One JSON object per line, one line per question.

```json
{"qid":"val_0001","dataset":"triviaqa","split":"validation","question":"Question?","gold":["Answer"],"answer":"Answer","candidates":["Answer","Distractor"],"ptrues":[0.91,0.06],"verbalized":0.91,"nvc":0.74,"sc":0.8,"dinco":0.77,"token_prob":0.62,"correct":1,"calls":2,"tokens":{"prompt":120,"completion":18},"latency_ms":1840}
```

Required fields:

| Field | Type | Meaning |
|---|---|---|
| `qid` | string | `val_0001`, `train_0001` or `d01_q1` |
| `dataset` | string | `triviaqa` or `docqa` |
| `split` | string | `validation`, `train` or `docqa` |
| `question` | string | Question text |
| `gold` | array | Accepted answers; use `["__UNANSWERABLE__"]` if none |
| `answer` | string | Main generated answer |
| `candidates` | array | Main answer plus distractors, in rank order |
| `ptrues` | array | P(true) for each candidate |
| `verbalized` | number or null | P(true) of the main answer |
| `nvc` | number or null | NLI-normalised verbalized confidence |
| `sc` | number or null | Self-consistency |
| `dinco` | number or null | DiNCo confidence |
| `token_prob` | number or null | Length-normalised token probability |
| `correct` | 0 or 1 | Judge result |
| `calls` | integer | Model generation calls |
| `tokens` | object | `prompt` and `completion` token counts |
| `latency_ms` | number | End-to-end latency |

## 4. Probe labels: `results/A/probe_labels.jsonl`

One JSON object per line.

```json
{"qid":"train_0001","dinco_conf":0.73,"hidden_path":"hidden_states/train_0001.pt","answer":"Answer","correct":1,"model":"Qwen/Qwen3-4B-Instruct-2507"}
```

Rules:

- `hidden_path` points to a 1-D tensor saved from the last non-padding token of question plus generated answer, last Transformer layer.
- The probe input must include the generated answer. A question-only hidden state predicts question difficulty, not answer correctness.
