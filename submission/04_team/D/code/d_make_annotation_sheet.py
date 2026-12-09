"""Part D: blind second-annotation sheet for C's 80 Document-QA questions.

The sheet shows only the question and the document. C's labels (answerability, type, gold answer,
page) are NOT shown, so the second annotation is independent.

Usage (from the repository root):
    python 04_team/D/code/d_make_annotation_sheet.py
Requires: openpyxl
Output: 04_team/D/annotation/d_annotation_sheet.xlsx
"""
import json
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[3]
C_DATASET = ROOT / "04_team" / "C" / "document_qa_dataset.json"
OUT = ROOT / "04_team" / "D" / "annotation" / "d_annotation_sheet.xlsx"

PROTOCOL = [
    "Second annotation protocol (Part D)",
    "",
    "Goal: label every question independently of annotator C. Do not open C's document_qa_dataset.json before you finish.",
    "",
    "For each row:",
    "1. Open 04_team/C/docs/<document_id>.pdf and search for the information the question asks about.",
    "2. D_answerable: Yes if the document states the answer; No if it does not.",
    "3. D_question_type:",
    "   single_answer: the question asks for one stated fact (a number, a name, a definition).",
    "   conditional:   the answer depends on a specific subgroup, setting or condition named in the question",
    "                  (e.g. 'among pupils with medium prior attainment', 'for the 13B model').",
    "   unanswerable:  the document does not contain the answer.",
    "4. D_answer: a short answer copied or paraphrased from the document. Leave empty if unanswerable.",
    "5. D_page: the PDF page number (as shown by the PDF viewer) where the answer is. Empty if unanswerable.",
    "6. D_comment: anything unclear (ambiguous question, two possible answers, table hard to read).",
    "",
    "Rules: use only the document, no outside knowledge; one row at a time; do not change answers after",
    "seeing C's labels. Disagreements are discussed afterwards and the decision is recorded separately.",
]


def main():
    docs = json.loads(C_DATASET.read_text(encoding="utf-8"))
    # Preserve D's historical IDs when C uses zero-padded question numbers.
    for doc in docs:
        for q in doc["questions"]:
            q["question_id"] = {'DOC07_Q06': 'DOC07_Q6', 'DOC07_Q07': 'DOC07_Q7', 'DOC07_Q08': 'DOC07_Q8', 'DOC09_Q06': 'DOC09_Q6', 'DOC09_Q07': 'DOC09_Q7', 'DOC09_Q08': 'DOC09_Q8'}.get(q["question_id"], q["question_id"])
    rows = [(q["question_id"], doc["document_id"], doc["document_title"], q["question"])
            for doc in docs for q in doc["questions"]]
    assert len(rows) == 80

    wb = Workbook()
    ws = wb.active
    ws.title = "annotation"
    # Columns to fill come right after the question; the long document title goes last.
    header = ["question_id", "question", "D_answerable", "D_question_type", "D_answer", "D_page",
              "D_comment", "document_id", "document_title"]
    ws.append(header)
    for qid, doc_id, title, question in rows:
        ws.append([qid, question, None, None, None, None, None, doc_id, title])

    bold, fill = Font(bold=True), PatternFill("solid", fgColor="FFF2CC")
    for c in ws[1]:
        c.font = bold
    for col, width in zip("ABCDEFGHI", [11, 55, 13, 17, 35, 8, 25, 11, 50]):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for c in row[2:7]:
            c.fill = fill  # yellow = columns to fill in
    ws.freeze_panes = "B2"  # keep only the header row and the question id fixed

    yes_no = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True)
    types = DataValidation(type="list", formula1='"single_answer,conditional,unanswerable"', allow_blank=True)
    pages = DataValidation(type="whole", operator="between", formula1="1", formula2="20", allow_blank=True)
    for dv, col in [(yes_no, "C"), (types, "D"), (pages, "F")]:
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}81")

    info = wb.create_sheet("protocol")
    for line in PROTOCOL:
        info.append([line])
    info["A1"].font = bold
    info.column_dimensions["A"].width = 110

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
