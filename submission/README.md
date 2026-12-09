# Group submission assembly

The completed B component is assembled in `04_team/B/`, with exact frozen inputs,
analysis code, final results and source provenance. Its README gives the quick
and full CPU reproduction commands. The B snapshot omits personal speaking notes,
Q&A and the standalone preview PDF.

From this directory:

```bash
python 04_team/B/code/b_verify_frozen.py
python 04_team/B/code/b_reproduce.py --out-dir reproduced_B --verify
```

The full command needs the three packages pinned in B's analysis requirements;
it does not need a GPU or model weights. Do not include generated `reproduced_B/`
outputs again when creating the final group archive.

To finish the group submission, assemble A, C and D without breaking their
relative paths; add the final `group_name.pptx`, merge all English prompt records
into root `prompts.md`, and replace this assembly note with the brief agreed
contributions and run instructions. B's prompt record is prepared separately for
that merge. This folder is not yet the complete group submission.

Only one group ZIP is uploaded. The old empty template directories are not
required in the final archive. Public large-model weights and full upstream
datasets are not bundled; B includes exact selected questions and numeric scores.
