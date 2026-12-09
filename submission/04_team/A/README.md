# A: DiNCo reproduction and probe distillation

Contribution: 300-question TriviaQA reproduction and a small confidence probe
trained on frozen Qwen hidden states (800 train / 200 dev / 300 test).

The notebook contains the inference, evaluation, CPU probe training and export
code, with saved outputs. `member_A_full_results/` contains the exported exact
split manifest, train/dev teacher rows, 300 evaluation predictions, numeric
probe features, final metrics, paired bootstrap results, cost measurements and
figures. `run_config.json` records model and upstream revisions.

For offline checking, run `python verify_submission.py` from the submission
root (standard library; NumPy additionally checks the feature array IDs).
For fresh model inference open the notebook in a GPU Colab environment, use
MODE="full" and follow its installation cell. It mounts Google Drive for its
work/output directory and downloads public models; these large backbone model
weights are not bundled.

The delivered export includes `probe_features.npz` and training history. The
small `probe.pt` checkpoint is not in this export. To recreate it without
rerunning teacher inference, load X_train/X_dev/X_test from that NPZ and their
aligned teacher rows, then run the notebook's CPU probe-training cell (cell 16,
one-based). It saves the head, train-only mean/std, revisions and selection
metadata. Existing test probe predictions are included for result validation.
