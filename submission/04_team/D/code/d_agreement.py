"""Part D: inter-annotator agreement between annotator C (original labels) and annotator D (second, blind labels).

Step 1 (after D has filled annotation/d_annotation_sheet.xlsx):
    python 04_team/D/code/d_agreement.py
  -> Cohen's kappa for answerability and question type, page agreement, disagreement list,
     and annotation/d_answer_review.xlsx (C's gold answer next to D's answer).
Step 2 (after D has filled the column D_agrees in d_answer_review.xlsx):
    run the same command again -> answer agreement rate is added to the summary.

Cohen's kappa:  kappa = (p_o - p_e) / (1 - p_e)
  p_o = share of questions where the two annotators give the same label (observed agreement)
  p_e = sum over labels k of P_C(k) * P_D(k)  (agreement expected by chance if the two annotators
        labelled independently with their own label frequencies)

Requires: openpyxl (scikit-learn optional, used only as a cross-check)
"""
import csv
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[3]
ANN = ROOT / "04_team" / "D" / "annotation"
SHEET = ANN / "d_annotation_sheet.xlsx"
REVIEW = ANN / "d_answer_review.xlsx"
ITEMS = ROOT / "04_team" / "D" / "data" / "d_stress_items.jsonl"
SEED, N_BOOT = 17, 2000


def load_c():
    docs = json.loads((ROOT / "04_team" / "C" / "document_qa_dataset.json").read_text(encoding="utf-8"))
    # Preserve D's historical IDs when C uses zero-padded question numbers.
    for doc in docs:
        for q in doc["questions"]:
            q["question_id"] = {'DOC07_Q06': 'DOC07_Q6', 'DOC07_Q07': 'DOC07_Q7', 'DOC07_Q08': 'DOC07_Q8', 'DOC09_Q06': 'DOC09_Q6', 'DOC09_Q07': 'DOC09_Q7', 'DOC09_Q08': 'DOC09_Q8'}.get(q["question_id"], q["question_id"])
    return {q["question_id"]: q for doc in docs for q in doc["questions"]}


def load_d():
    ws = load_workbook(SHEET, read_only=True)["annotation"]
    rows = list(ws.iter_rows(values_only=True))
    header = list(rows[0])
    out = {}
    for r in rows[1:]:
        d = dict(zip(header, r))
        if d["question_id"]:
            out[d["question_id"]] = d
    return out


def cohen_kappa(a, b):
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[k] / n * cb[k] / n for k in set(a) | set(b))
    kappa = (p_o - p_e) / (1 - p_e) if p_e < 1 else float("nan")
    return kappa, p_o, p_e


def bootstrap_kappa(a, b):
    rng = random.Random(SEED)
    n, vals = len(a), []
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        k = cohen_kappa([a[i] for i in idx], [b[i] for i in idx])[0]
        if not math.isnan(k):
            vals.append(k)
    vals.sort()
    return vals[int(.025 * len(vals))], vals[int(.975 * len(vals)) - 1]


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def confusion(a, b, labels):
    return [[sum(1 for x, y in zip(a, b) if x == r and y == c) for c in labels] for r in labels]


def norm_text(s):
    s = str(s or "").lower().replace(",", "")
    return " ".join(re.findall(r"[a-z0-9.%]+", s)).strip(" .")


def numbers(s):
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(s or "").replace(",", ""))}


def auto_match(gold, answer):
    """Conservative automatic match; everything else is decided by hand in d_answer_review.xlsx."""
    g, a = norm_text(gold), norm_text(answer)
    if not a:
        return False
    if g == a or g in a or a in g:
        return True
    ng, na = numbers(gold), numbers(answer)
    return bool(ng) and ng == na


def write_csv(path, rows, header):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    c, d = load_c(), load_d()
    ids = sorted(c)
    missing = [q for q in ids if not d.get(q, {}).get("D_answerable") or not d[q].get("D_question_type")]
    if missing:
        raise SystemExit(f"{len(missing)} rows are not filled yet, e.g. {missing[:5]}")

    summary = []
    # 1) answerability (Yes / No)
    a = ["Yes" if c[q]["answerable"] else "No" for q in ids]
    b = [str(d[q]["D_answerable"]).strip() for q in ids]
    k, po, pe = cohen_kappa(a, b)
    lo, hi = bootstrap_kappa(a, b)
    summary.append(["answerable", len(ids), po, pe, k, lo, hi])
    write_csv(ANN / "d_confusion_answerable.csv",
              [[f"C={r}"] + row for r, row in zip(["Yes", "No"], confusion(a, b, ["Yes", "No"]))],
              ["", "D=Yes", "D=No"])

    # 2) question type (3 classes)
    types = ["single_answer", "conditional", "unanswerable"]
    a_t = [c[q]["question_type"] for q in ids]
    b_t = [str(d[q]["D_question_type"]).strip() for q in ids]
    k_t, po_t, pe_t = cohen_kappa(a_t, b_t)
    lo_t, hi_t = bootstrap_kappa(a_t, b_t)
    summary.append(["question_type", len(ids), po_t, pe_t, k_t, lo_t, hi_t])
    write_csv(ANN / "d_confusion_question_type.csv",
              [[f"C={r}"] + row for r, row in zip(types, confusion(a_t, b_t, types))],
              [""] + [f"D={t}" for t in types])

    try:  # cross-check the hand-written formula against scikit-learn
        from sklearn.metrics import cohen_kappa_score
        assert abs(cohen_kappa_score(a, b) - k) < 1e-9 and abs(cohen_kappa_score(a_t, b_t) - k_t) < 1e-9
        print("kappa matches sklearn.metrics.cohen_kappa_score")
    except ImportError:
        pass

    # 3) page agreement, on questions both annotators call answerable
    both = [q for q, x, y in zip(ids, a, b) if x == "Yes" and y == "Yes"]
    pdf_page = {}
    if ITEMS.exists():  # page where d_build_passages.py found the answer sentence in the PDF
        for line in ITEMS.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            pdf_page[r["question_id"]] = r["anchor_pdf_page"]
    page_rows = []
    for q in both:
        dp = d[q].get("D_page")
        page_rows.append([q, c[q]["page"], dp, pdf_page.get(q), c[q]["page"] == dp])
    k_page = sum(r[-1] for r in page_rows)
    summary.append(["page (both answerable)", len(page_rows), k_page / len(page_rows), "", "", *wilson(k_page, len(page_rows))])
    write_csv(ANN / "d_page_check.csv", page_rows, ["question_id", "C_page", "D_page", "pdf_text_page", "C_equals_D"])

    # 4) disagreement list for the discussion with C
    dis = []
    for q, x, y, xt, yt in zip(ids, a, b, a_t, b_t):
        if x != y or xt != yt:
            dis.append([q, c[q]["question"], x, y, xt, yt, d[q].get("D_comment") or ""])
    write_csv(ANN / "d_disagreements.csv", dis,
              ["question_id", "question", "C_answerable", "D_answerable", "C_type", "D_type", "D_comment"])

    # 5) answer agreement: build the review sheet once, then read D's decisions
    if not REVIEW.exists():
        wb = Workbook()
        ws = wb.active
        ws.title = "review"
        ws.append(["question_id", "question", "C_gold_answer", "D_answer", "auto_match", "D_agrees", "note"])
        for q in both:
            m = auto_match(c[q]["gold_answer"], d[q].get("D_answer"))
            ws.append([q, c[q]["question"], c[q]["gold_answer"], d[q].get("D_answer"), m, "Yes" if m else None, None])
        dv = DataValidation(type="list", formula1='"Yes,No,Partly"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"F2:F{len(both) + 1}")
        for cell in ws[1]:
            cell.font = Font(bold=True)
        for col, w in zip("ABCDEFG", [11, 40, 32, 32, 11, 10, 25]):
            ws.column_dimensions[col].width = w
        todo = PatternFill("solid", fgColor="FFF2CC")
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            if not row[4].value:  # auto_match FALSE: D decides D_agrees by hand
                row[5].fill = todo
                row[6].fill = todo
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = f"A1:G{len(both) + 1}"
        wb.save(REVIEW)
        print(f"wrote {REVIEW}: fill D_agrees for rows where auto_match is FALSE, then run again")
    else:
        rows = list(load_workbook(REVIEW, read_only=True)["review"].iter_rows(values_only=True))[1:]
        decided = [r for r in rows if r[5] in ("Yes", "No", "Partly")]
        if len(decided) < len(rows):
            print(f"answer review: {len(rows) - len(decided)} rows still empty")
        if decided:
            k_ans = sum(r[5] == "Yes" for r in decided)
            summary.append(["answer (both answerable)", len(decided), k_ans / len(decided), "", "", *wilson(k_ans, len(decided))])

    header = ["label", "n", "observed_agreement", "chance_agreement", "cohen_kappa", "ci95_low", "ci95_high"]
    write_csv(ANN / "d_agreement_summary.csv", summary, header)
    for r in summary:
        print(dict(zip(header, [round(x, 4) if isinstance(x, float) else x for x in r])))
    print(f"{len(dis)} disagreements -> {ANN / 'd_disagreements.csv'}")


if __name__ == "__main__":
    main()
