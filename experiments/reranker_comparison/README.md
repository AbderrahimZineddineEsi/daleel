# Mizan V2 or v3-Turbo?

Compares the two rerankers on pairs that have their full answer text. v3-Turbo won, and Daleel uses it. The conclusions are in [docs/benchmarks.md](../../docs/benchmarks.md#3-reranker-upgrade-mizan-v2--v3-turbo).

| File | What is in it |
| :--- | :--- |
| `compare_rerankers.py` | The test |
| `results.json` | All metrics, for both search modes and each group of labels, with 95% intervals (made 2026-12-26) |
| `scores_v2.npy`, `scores_v3.npy` | The score of every pair |

```bash
python experiments/reranker_comparison/compare_rerankers.py score    # about 25 minutes on a GTX 1050
python experiments/reranker_comparison/compare_rerankers.py report
```

It needs the labeled pairs (`data/dataset_10k_multi_scholar.csv` and `experiments/laya_v2/data/minimax_7034/`), which are not in this repository. Delete the two score files to score again. Questions where every fatwa, or none, is correct are left out, because there is nothing to rank.
