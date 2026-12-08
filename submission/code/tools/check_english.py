"""Scan a folder or zip for Chinese characters in text, code, and PPTX files."""

import argparse
import os
import re
import tempfile
import zipfile

from pptx import Presentation

CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
TEXT_EXT = {".md", ".txt", ".py", ".csv", ".json", ".jsonl", ".tex", ".html", ".yml", ".yaml"}
SKIP_EXT = {".pth", ".pt", ".pkl", ".png", ".pdf", ".zip", ".pyc"}


def scan_text(name, text, hits):
    for i, line in enumerate(text.splitlines(), 1):
        if CJK.search(line):
            hits.append((name, i, line.strip()[:200]))


def scan_pptx(path, hits):
    prs = Presentation(path)
    for si, slide in enumerate(prs.slides, 1):
        for shape in slide.shapes:
            if shape.has_text_frame:
                scan_text(f"{path}::slide{si}", shape.text_frame.text, hits)
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        scan_text(f"{path}::slide{si}", cell.text, hits)
        if slide.has_notes_slide:
            scan_text(f"{path}::slide{si}::notes", slide.notes_slide.notes_text_frame.text, hits)


def scan_folder(root, hits):
    for dirpath, _, filenames in os.walk(root):
        for filename in filenames:
            path = os.path.join(dirpath, filename)
            ext = os.path.splitext(filename)[1].lower()
            if CJK.search(filename):
                hits.append((path, 0, "CJK in filename"))
            if ext in SKIP_EXT:
                continue
            if ext == ".pptx":
                scan_pptx(path, hits)
            elif ext in TEXT_EXT:
                try:
                    with open(path, encoding="utf-8", errors="ignore") as f:
                        scan_text(path, f.read(), hits)
                except OSError:
                    pass


def scan_zip(path, hits):
    with zipfile.ZipFile(path) as z:
        with tempfile.TemporaryDirectory() as tmp:
            for info in z.infolist():
                name = info.filename
                ext = os.path.splitext(name)[1].lower()
                if CJK.search(name):
                    hits.append((name, 0, "CJK in filename"))
                if ext in SKIP_EXT:
                    continue
                data = z.read(info)
                if ext == ".pptx":
                    out = os.path.join(tmp, os.path.basename(name))
                    with open(out, "wb") as f:
                        f.write(data)
                    scan_pptx(out, hits)
                elif ext in TEXT_EXT:
                    scan_text(name, data.decode("utf-8", errors="ignore"), hits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    hits = []
    if os.path.isdir(args.path):
        scan_folder(args.path, hits)
    elif args.path.lower().endswith(".zip"):
        scan_zip(args.path, hits)
    else:
        raise SystemExit("path must be a folder or .zip")
    if hits:
        print(f"FOUND {len(hits)} CJK lines")
        for name, line, text in hits[:50]:
            print(f"{name}:{line}: {text}")
        raise SystemExit(1)
    print("PASS: no Chinese characters found in text, code, filenames, or PPTX content")


if __name__ == "__main__":
    main()
