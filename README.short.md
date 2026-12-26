# Daleel

**Ask a question in Arabic and find the fatwas that really answer it.** Daleel searches 39,571 fatwas by meaning, from Ibn Baz, Ibn Uthaymeen, the Permanent Committee (Al-Lajnah Ad-Daimah) and Saleh Al-Fawzan. A model I fine-tuned then marks which results answer your question and which are only on the same topic.

It runs on a laptop, for free, with no API key.

[**Try the live demo**](https://huggingface.co/spaces/ZenoAbderrahim/daleel) · [Model](https://huggingface.co/ZenoAbderrahim/laya-multilingual-fatwa-relevance) · [Dataset](https://huggingface.co/datasets/ZenoAbderrahim/binbaz_fatwas_rag) · [Run on Colab](https://colab.research.google.com/github/AbderrahimZineddineEsi/daleel/blob/main/notebooks/02_run_on_colab.ipynb)

![Results for "is car insurance permissible?": each fatwa is marked as answering the question or not](docs/images/demo-results.png)

## How it works

```mermaid
flowchart LR
    Q[Question] --> E[Search by meaning<br/>Qwen3 embeddings] --> R[Rerank<br/>Mizan v3 Turbo] --> J[Does it answer?<br/>my fine-tuned model] --> O[Results]
    J -.-> C[Do the scholars agree?<br/>optional, LLM] -.-> O
```

You can compare scholars side by side or get one ranked list. Optional steps use Gemini or OpenRouter to translate the question, compare the scholars and write a summary.

## Results

The judge is a 322M-parameter model trained on 18,039 question and fatwa pairs. Tested on 1,000 pairs from 200 questions it had never seen:

| | Before (v1) | Now (v2) |
| :--- | :---: | :---: |
| All 1,000 pairs | 68.0% | **85.6%** |
| Written fatwas (400) | 61.5% | **77.8%** |
| YouTube fatwas, Saleh Al-Fawzan (300) | 75.3% | **86.0%** |
| YouTube fatwas, a scholar not in the training data (300) | 69.3% | **95.7%** |

Accuracy at a cutoff of 0.50. The app uses 0.30, which misses fewer real answers (84.9% on all pairs).

**The trade-off:** v2 wrongly accepts 9% of the fatwas that do not answer, down from 40% in v1, but it finds 73% of the real answers instead of 86%. With the 0.30 cutoff, it finds 83% and wrongly accepts 14%.

**What made the difference:** 70% of the v1 training rows had lost their answer text because of a wrong column name, so v1 had mostly learned from titles. I repaired the data, trained 8 versions to compare the choices, and kept the best.

**The reranker was tested too:** on 10,030 pairs, Mizan v3 Turbo put a correct fatwa first in 82.2% of questions, against 77.0% for the older version.

**Limits:** AI models labelled both the training data and the test pairs. Only the uncertain test pairs had a second check, and no scholar has reviewed the labels. Written fatwas, most of what the app searches, are also its weakest group.

More: [all benchmarks](docs/benchmarks.md) · [the full experiment report](docs/daleel-laya-v2-experimentation-report.md)

## Run it

```bash
git clone https://github.com/AbderrahimZineddineEsi/daleel.git
cd daleel
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

The first start downloads the fatwas and the models. A search takes about 7 seconds on a 3 GB GTX 1050. [Hardware and options](docs/running.md)

## Code

| Folder | What is in it |
| :--- | :--- |
| `daleel/` | The search engine, the AI steps and the web page. [Map, and how to reuse or remove parts](docs/architecture.md#code-map) |
| `tests/` | Automated tests: `pip install -r requirements-dev.txt && pytest`. They need no GPU, model or key |
| `notebooks/`, `experiments/` | Data preparation, training and evaluation |
| `deploy/huggingface/` | The live demo |

Built with PyTorch, sentence-transformers, Hugging Face, [Laya](https://pypi.org/project/laya/) and Gradio.

## License

[MIT](LICENSE). Daleel is a search tool, not a source of religious rulings. Check every fatwa at its original source and ask a qualified scholar.
