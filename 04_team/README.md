# Team Work Areas

Each member has one folder:

- `A/` — reproduction, probe, and A's report section
- `B/` — ablation, cascade, cost analysis, report section, figure, slides, small result tables
- `C/` — document-QA data, annotation protocol, transfer and selective-prediction results
- `D/` — second annotation, agreement, misleading-document stress test

Put here:

- code and analysis scripts that other members need;
- small data files (question sets, annotations, label files);
- report sections, figures, and slides.

Do **not** put here:

- model weights;
- `.pth`, `.pt`, `.pkl` artefacts;
- full raw datasets;
- `prompts.md` or personal work logs;
- archives or temporary outputs.

Use a branch and a Pull Request. Do not commit directly to `main`.

C's document-QA files go in `04_team/C/`. B's code remains in the repository root as `b_*.py`; B's report materials are in `04_team/B/`.
