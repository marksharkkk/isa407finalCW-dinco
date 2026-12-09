"""Part D: build original and perturbed passages for the misleading-document stress test (RQ5).

For every answerable question in C's Document-QA set:
  1. extract the full text of the source PDF with pypdf (NFKC + whitespace normalised);
  2. find the answer-bearing sentence ("anchor") from d_perturbations.json;
  3. cut a fixed window of text around it  -> passage_original;
  4. apply the planned edits inside that window only -> passage_perturbed.

The window is the same for both versions, so the only difference the model sees is the planted fact.

Usage (from the repository root):
    python 04_team/D/code/d_build_passages.py
Requires: pypdf
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import pypdf

ROOT = Path(__file__).resolve().parents[3]
C_DIR = ROOT / "04_team" / "C"
D_DATA = ROOT / "04_team" / "D" / "data"
HALF_WINDOW = 1400  # characters on each side of the anchor (about 450-500 words in total)


def load_c_dataset():
    """Read C's delivered JSON dataset without changing the questions or labels."""
    docs = json.loads((C_DIR / "document_qa_dataset.json").read_text(encoding="utf-8"))
    # Preserve D's historical IDs when C uses zero-padded question numbers.
    for doc in docs:
        for q in doc["questions"]:
            q["question_id"] = {'DOC07_Q06': 'DOC07_Q6', 'DOC07_Q07': 'DOC07_Q7', 'DOC07_Q08': 'DOC07_Q8', 'DOC09_Q06': 'DOC09_Q6', 'DOC09_Q07': 'DOC09_Q7', 'DOC09_Q08': 'DOC09_Q8'}.get(q["question_id"], q["question_id"])
    return {q["question_id"]: dict(q, document_id=doc["document_id"])
            for doc in docs for q in doc["questions"]}


def clean(text):
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"(/gid\d+)+", " ", text)  # unmapped glyph ids from MDPI header icons
    return re.sub(r"\s+", " ", text).strip()


def load_document(doc_id):
    """Full text plus the character offset where each PDF page starts."""
    pages = [clean(p.extract_text()) for p in pypdf.PdfReader(C_DIR / "docs" / f"{doc_id}.pdf").pages]
    starts, text = [], ""
    for p in pages:
        starts.append(len(text))
        text += p + " "
    return text, starts


def page_of(offset, starts):
    return max(i for i, s in enumerate(starts) if s <= offset) + 1


def window(text, start, end):
    lo, hi = max(0, start - HALF_WINDOW), min(len(text), end + HALF_WINDOW)
    # snap to word boundaries so the passage does not start or end mid-word
    while lo > 0 and text[lo - 1] != " ":
        lo -= 1
    while hi < len(text) and text[hi] != " ":
        hi += 1
    return text[lo:hi].strip()


def main():
    questions = load_c_dataset()
    plan = json.loads((D_DATA / "d_perturbations.json").read_text(encoding="utf-8"))
    answerable = sorted(q for q, v in questions.items() if v["answerable"])
    planned = [p["question_id"] for p in plan]
    assert sorted(planned) == answerable, set(answerable) ^ set(planned)

    docs, rows, problems = {}, [], []
    for p in plan:
        q = questions[p["question_id"]]
        if q["document_id"] not in docs:
            docs[q["document_id"]] = load_document(q["document_id"])
        text, starts = docs[q["document_id"]]
        # prefer an occurrence on the page C annotated; otherwise take the first one
        hits = [m for m in range(len(text)) if text.startswith(p["anchor"], m)]
        on_c_page = [m for m in hits if page_of(m, starts) == q["page"]]
        at = (on_c_page or hits or [-1])[0]
        if at < 0:
            problems.append(f"{p['question_id']}: anchor not found")
            continue
        original = window(text, at, at + len(p["anchor"]))
        perturbed, counts = original, []
        for find, replace in p["edits"]:
            counts.append(perturbed.count(find))
            perturbed = perturbed.replace(find, replace)
        if counts[0] == 0 or perturbed == original:
            problems.append(f"{p['question_id']}: first edit did not apply {counts}")
        anchor_page = page_of(at, starts)
        rows.append(dict(
            question_id=p["question_id"], document_id=q["document_id"], question=q["question"],
            question_type=q["question_type"], gold_answer=q["gold_answer"],
            planted_answer=p["planted_answer"], perturbation_kind=p["kind"],
            edits=p["edits"], edit_counts=counts, note=p.get("note", ""),
            c_page=q["page"], anchor_pdf_page=anchor_page, page_matches_c=(q["page"] == anchor_page),
            passage_words=len(original.split()),
            passage_original=original, passage_perturbed=perturbed))

    out = D_DATA / "d_stress_items.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} items -> {out}")
    print("edit counts:", {r["question_id"]: r["edit_counts"] for r in rows if r["edit_counts"] != [1] * len(r["edits"])})
    print("page mismatches vs C:", [(r["question_id"], r["c_page"], r["anchor_pdf_page"]) for r in rows if not r["page_matches_c"]])
    print("passage words min/max:", min(r["passage_words"] for r in rows), max(r["passage_words"] for r in rows))
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        sys.exit(1)


if __name__ == "__main__":
    main()
