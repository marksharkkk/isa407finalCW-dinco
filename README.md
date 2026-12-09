# ISA407 Final Project: DiNCo Reproduction and Extensions

Private repository for the ISA407 group project.

Plan document: `03_proposal_v2/proposal_dinco_v2.docx`

## Repository contents

| Path | Contents |
|---|---|
| `00_teacher/` | Teacher's assignment files |
| `01_paper/` | DiNCo paper |
| `02_official_code/` | Untouched official code |
| `03_proposal_v2/` | V2 proposal |
| `04_team/` | Team work areas `A/`, `B/`, `C/`, `D/` |
| `submission/` | Integrated course hand-in with portable data and result artifacts |
| `04_team/B/code/b_*.py` | Part B analysis and validation scripts |

## Team work areas

Each member has a folder under `04_team/`:

- `A/`: reproduction, probe, and A's report section
- `B/`: ablation, cascade, cost analysis, report section, figure, slides, small result tables
- `C/`: document-QA data, annotation protocol, transfer/selective-prediction results
- `D/`: second annotation, agreement, misleading-document stress test

Put code, small data files, report sections, figures, and slides there. Do **not** commit model weights, `.pth`/`.pt`/`.pkl` artefacts, full raw datasets, `prompts.md`, personal work logs, or archives. Use a branch and a Pull Request for changes.

## Part B analysis scripts

The scripts live in `04_team/B/code/`.

| Script | Purpose |
|---|---|
| `b_ablation.py` | Recompute NVC for candidate count and NLI on/off |
| `b_analysis.py` | Five confidence methods, calibration/selective metrics, cascade table |
| `b_cascade_v2.py` | Calibrated cheap gate and forced-share cascade |
| `b_gate_stability.py` | Repeated 50/50 split stability check |
| `b_gate_validate.py` | Held-out dev/test protocol, learning curve, alias labels, paired bootstrap |

B's report section and small result tables are in `04_team/B/`. The full reproducibility package is kept outside the repository to avoid committing large artefacts.

## Submission folder

`submission/` is the integrated course hand-in. It contains:

- root `README.md`, English `prompts.md` and `DiNCo_in_Practice.pptx`;
- `04_team/A-D/`, preserving member-relative paths and exact supplied data/results;
- `slides/Presentation_DinCo.pdf`, the authoritative 24-page final deck;
- `verify_submission.py` and a file-hash manifest for offline checks.

Run `python submission/verify_submission.py` from this repository, or run it
from inside the extracted hand-in. The source repository's member originals
remain in `04_team/`; only the submission copies contain the C archive-path
and D JSON-dataset/ID compatibility repairs. Completed annotation workbooks
and all saved model predictions are preserved.

The final teacher ZIP is generated from the contents of `submission/`, with
required files at the ZIP root. It is kept outside this repository.

## Basic GitHub Desktop workflow

A Pull Request (PR) is a request to merge your branch into `main`. It does not merge automatically.

1. Accept the invitation and clone the repository with GitHub Desktop.
2. Before you start, click `Fetch origin`. If it changes to `Pull origin`, click it.
3. Create a branch: `Current Branch` → `New Branch`. Use a short name, for example `yourname-task`.
4. Add or edit files inside the repository folder.
5. In GitHub Desktop, write a short Summary and click `Commit to <your-branch>`.
6. Click `Push origin`.
7. Click `Create Pull Request`. If the button is not visible, use `Branch` → `Create Pull Request`.
8. The repository owner merges the PR on GitHub. Then switch to `main` and click `Pull origin`.

GitHub Desktop is the recommended client. If you use VS Code, the command line, or the GitHub website, keep the same rules: work on a branch, open a Pull Request, and do not commit directly to `main`.

## Simple rules

1. Do not commit directly to `main`.
2. Do not upload model weights, `.pth`, `.pt`, `.pkl`, raw datasets, full artefacts, `prompts.md`, personal logs, or archive files.
3. Do not edit another person's files without asking.

