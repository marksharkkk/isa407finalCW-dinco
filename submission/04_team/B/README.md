# Part B

| Item | Path |
|---|---|
| Exact inputs | `data/inputs/` |
| Main results | `data/enhanced/` |
| Alias-label audit | `data/alias_audit/` |
| Inference source | `code/original_inference/` |
| Dependencies | `requirements-analysis.txt` |

```bash
python 04_team/B/code/b_verify_frozen.py
python 04_team/B/code/test_shared_metrics.py
python 04_team/B/code/b_reproduce.py --out-dir reproduced_B --verify
```
