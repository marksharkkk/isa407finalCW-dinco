# Merge B into the group presentation

Use the four frames in `B_frames.tex`. All plot coordinates and the cascade
flowchart are embedded; no additional image uploads are needed.

1. In the existing group preamble, add these lines only if absent:

```tex
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
```

2. Keep the group's B divider. Replace only B's four content frames (Ablations
   Setup, Ablation Results, Confidence Cascade, Cascade Results) with the complete
   contents of `B_frames.tex`, including its enclosing group.
3. Keep the group title, theme, global page numbering and all other members'
   frames. Do not replace the shared `main.tex` with the standalone preview.
4. Recompile and check the four B pages. The main talk is about two minutes;
   detailed caveats and audit evidence are in `QA.md`.

The original shared project was still view-only when checked on 9 December.
This package is ready for an editor to merge; it does not claim the shared
project has already been changed. The standalone PDF is the immediate rehearsal
and backup copy. To compile the preview yourself, upload both `main.tex` and
`B_frames.tex` together; the wrapper inputs the shared frames.
