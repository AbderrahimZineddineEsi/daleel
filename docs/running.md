# Running Daleel: hardware and options

## Hardware

| Model | Params | Approx. VRAM |
| :--- | :---: | :---: |
| Qwen3-Embedding-0.6B | 0.6B | ~2.8 GB |
| Mizan-Rerank-v3-Turbo | 149M | ~0.6 GB weights in fp32, ~1 GB peak at batch 4 (fp16 on newer GPUs) |
| Laya fatwa-relevance judge | 322M | ~1.3 GB |

```bash
# 3–4 GB GPU (e.g. GTX 1050): embedder on CPU, the rest on GPU (~2.6 GB used in testing)
python app.py --embedder-device cpu --reranker-device cuda --judge-device cuda

# 6 GB+ GPU or Colab T4: everything on GPU
python app.py --embedder-device cuda --reranker-device cuda --judge-device cuda

# CPU only
python app.py --embedder-device cpu --reranker-device cpu --judge-device cpu
```

## CLI options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--embedder-device` | `cpu` | `cpu`, `cuda`, or `auto` |
| `--reranker-device` | `auto` | `auto`, `cuda`, or `cpu` |
| `--judge-device` | `auto` | `auto`, `cuda`, or `cpu` (local Laya judge) |
| `--data-dir` | `./data` | Corpus + embeddings folder (or set `FATWA_DATA_DIR`) |
| `--no-download` | off | Don't fetch missing files from Hugging Face |
| `--no-warmup` | off | Skip the startup warmup query |
| `--host` / `--port` | `127.0.0.1` / `7860` | Server address |
| `--share` | off | Create a temporary public Gradio link |
| `--no-browser` | off | Don't open a browser tab on startup |

## YouTube fatwas

**Fatwas transcribed from YouTube.** On start, the app downloads every Hugging Face dataset tagged `daleel-fatwas`
whose owner is in `DALEEL_EXTRA_AUTHORS` (default `ZenoAbderrahim`; set it to `""` to turn this off). You can also
name repos directly in `DALEEL_EXTRA_DATASETS`. The tagged datasets are made by Tadqeeq's Kaggle notebook (Wahy-Transcriber repo,
`youtube_fatwas/`). Each one is its own scholar, such as **Saleh Al-Fawzan (YouTube)** and **Aziz Farhan Al-Anazi (YouTube)**, and each of its fatwas has a "Watch on YouTube"
button. Private datasets need `HF_TOKEN`. Hand-made folders in `data/extra/<name>/` (`clean.csv` + `embeddings.pt`)
also load; a video found twice is kept once.
