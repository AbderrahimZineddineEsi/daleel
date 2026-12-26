# Does a query prompt help the first search step?

Compares plain questions with 7 instruction prompts for `Qwen3-Embedding-0.6B`. Plain questions won, so Daleel uses no prompt. The conclusions are in [docs/benchmarks.md](../../docs/benchmarks.md#4-embedder-query-mode-raw-vs-instruction-prompted).

| File | What is in it |
| :--- | :--- |
| `tune_embedder_prompts.py` | The test |
| `results/dev_results_600.json` | All 8 variants on 600 development questions |
| `results/eval_fp16.json` | The best 5 on the 55 YouTube questions and Slice C |
| `results/fp32_check_fp32.json` | 3 of them again at full precision (the YouTube numbers in the README) |

The results were made on 2026-12-11. The script was later adapted to the `daleel` package.

```bash
python experiments/embedder_query_prompt/tune_embedder_prompts.py --stage fp32_check --dtype fp32 --device cpu \
    --prompts 01_raw_baseline 02_qwen_default_query 08_arabic_instruct
```

It overwrites the matching file in `results/`. The Saleh Al-Fawzan YouTube fatwas must be in `data/extra/`; that dataset is private. The `dev` stage also needs the DeepSeek training pairs, which are not in this repository.
