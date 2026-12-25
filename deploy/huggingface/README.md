---
title: Daleel
emoji: 📖
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.17.3
python_version: "3.12"
app_file: app.py
license: mit
short_description: Search Arabic fatwas and see which ones answer you
models:
  - ZenoAbderrahim/laya-multilingual-fatwa-relevance
  - Qwen/Qwen3-Embedding-0.6B
  - ALJIACHI/Mizan-Rerank-v3-Turbo
datasets:
  - ZenoAbderrahim/binbaz_fatwas_rag
---

# Daleel

Ask a question in Arabic and find fatwas by meaning. A fine-tuned model marks which ones really answer it.

This demo searches the written fatwas of Ibn Baz, Ibn Uthaymeen, the Permanent Committee and Saleh Al-Fawzan. Translation, consensus and summaries need an API key, so they are only in the [full version](https://github.com/AbderrahimZineddineEsi/daleel).

It is a search tool, not a source of rulings. Check every fatwa at its original source.
