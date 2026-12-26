# Daleel Laya v2 Experiments (`M0`–`M8`)

Complete data-generation, fine-tuning, and 1,000-pair independent evaluation workspace for Daleel's v2 relevance judge (`laya-multilingual`, 322M).

- **Full Report:** [`REPORT.md`](REPORT.md) *(also mirrored at [`../../docs/daleel-laya-v2-experimentation-report.md`](../../docs/daleel-laya-v2-experimentation-report.md))*
- **Hugging Face Model Hub:** Production `M6` live at [`ZenoAbderrahim/laya-multilingual-fatwa-relevance`](https://huggingface.co/ZenoAbderrahim/laya-multilingual-fatwa-relevance) (`v1` archived at tag `v1`); full 8-run archive `ZenoAbderrahim/daleel-laya-v2-experiments` *(currently private)*
- **Production Winner:** **`M6_base_full_unbal`** (`85.6%` acc / `0.828` F1 / `0.9191` ROC-AUC on 1,000-pair Slice C; `95.7%` on unseen Sheikh Al-Anazi YouTube; recommended cutoff `p = 0.30–0.35`)

## Directory Layout

| Folder | Contents |
|---|---|
| `notebooks/` | `daleel_laya_v2_kaggle.ipynb` (4-pair Kaggle T4×2 trainer) + generator `make_kaggle_notebook.py` |
| `scripts/` | Bundle builder (`build_dataset_bundle.py`), unified evaluators (`eval_all_models.py`, `eval_c3_and_merge_1k.py`), DeepSeek 10k scripts (`job2_mass/`), MiniMax 7k repair scripts (`minimax_relabel/`), Slice C scripts (`slice_c/`) |
| `kaggle_logs/` | Raw Kaggle commit logs & notebooks from Pairs 1–4 |
| `hf_results/` | Winning `M6_base_full_unbal` `run_summary.json` & `train_log.json`, plus `results_index.json` *(raw predictions and `M1`–`M5`/`M7`–`M8` kept local)* |
| `eval_unified/` | Unified `M0`–`M8` benchmark reports (`unified_report_1k.md`, `unified_report_1k.json`, `unified_report.md`, `unified_report.json`) + per-model predictions (`preds/M0..M8/`) |
| `slice_c/` | Complete 1,000-pair benchmark, labeled by a separate LLM; 122 less certain pairs got a second check (`slice_c_1000_gold.jsonl`, `slice_c_1000_laya.jsonl`, `slice_c_1000_manifest.json`) |
| `data/` | Frozen `daleel_laya_v2_bundle.zip` (`v2_clean_3teacher`), `bundle/`, `deepseek_10k/`, and `minimax_7034/` *(gitignored locally)* |
