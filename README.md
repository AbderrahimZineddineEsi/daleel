# Daleel: Multi-scholar RAG with a fine-tuned relevance judge

A retrieval pipeline over **39,646 Arabic fatwas** from four major Saudi scholars and institutions. You ask a question in any language; the system retrieves candidate rulings with dense embeddings, reranks them with a cross-encoder, and has a **fine-tuned 322M-parameter classifier** decide which fatwas actually answer the question. It runs fully locally with no API keys; LLMs are optional add-ons.

**[Try the live demo](https://huggingface.co/spaces/ZenoAbderrahim/daleel)** (free, no account needed; the optional LLM features, voting and YouTube fatwas are off there)

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20model-laya--multilingual--fatwa--relevance-purple)](https://huggingface.co/ZenoAbderrahim/laya-multilingual-fatwa-relevance)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-binbaz__fatwas__rag-yellow)](https://huggingface.co/datasets/ZenoAbderrahim/binbaz_fatwas_rag)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AbderrahimZineddineEsi/daleel/blob/main/notebooks/02_run_on_colab.ipynb)

![Search results for "ما حكم التأمين على السيارات؟" (is car insurance permissible?): Laya judges 6 of 8 fatwas as answering it and 2 as not](docs/images/demo-results.png)

<table>
  <tr>
    <td width="68%" valign="top"><img src="docs/images/demo-pipeline.png" alt="Pipeline tab with per-stage timings"></td>
    <td width="32%" valign="top"><img src="docs/images/demo-settings.png" alt="Settings drawer"></td>
  </tr>
  <tr>
    <td valign="top"><b>Pipeline tab</b>: per-stage timings for the same query: about 7 s end to end on a 3 GB GTX 1050 laptop GPU, reranking 80 candidates (20 per scholar).</td>
    <td valign="top"><b>Settings</b>: the local judge is on by default; cloud LLM features are off until you enable them.</td>
  </tr>
</table>

<details>
<summary>With the optional AI features on (scholar consensus + comparative summary)</summary>

![Results with AI consensus and comparative summary](docs/images/demo-ai-summary.png)

</details>

## Highlights

- **End-to-end RAG pipeline**: query rewrite → dense retrieval → cross-encoder reranking → relevance judging → cross-scholar consensus and summary, behind a bilingual (Arabic/English) Gradio UI.
- **Fine-tuned relevance judge (v2 — `M6`)**: distilled a **20,030-pair Clean 3-Teacher** dataset (DeepSeek V4.1 Flash + MiniMax-M3.1 + clean GPT-4o Mini) across written and YouTube ASR fatwas into a local 322M model (`laya-multilingual`). On 1,000 pairs from 200 unseen questions, labeled by a separate LLM, it reaches **85.6% accuracy / 0.828 Macro F1 / 0.919 ROC-AUC** (**+17.6 pp** over v1 `M0`), **95.7%** on a brand-new unseen YouTube scholar, and **96.0%** on conversational Arabic — at ~33 ms per decision on a Kaggle T4 GPU and zero API cost.
- **Audited data & ablation discipline**: caught and repaired a silent empty-answer bug affecting 70% of v1 labels, enforced strict question-level train/val splits (zero leakage), trained an 8-model controlled ablation matrix (`M1`–`M8`), and evaluated all 9 models (`M0`–`M8`) across 1,385 unseen pairs.
- **Model selection backed by benchmarks**: benchmarked teacher LLMs across both v1 (7 judges) and v2 (free serverless reasoning models), and selected `Mizan-Rerank-v3-Turbo` over V2 on 10,030 pairs (a correct fatwa first in 82.2% of questions vs. 77.0%).
- **Expandable via YouTube & human-in-the-loop**: auto-loads transcribed YouTube scholar datasets tagged `daleel-fatwas` (via Tadqeeq) and logs UI thumbs up/down feedback for future fine-tuning rounds.

## Tech Stack

| Area | Tools |
| :--- | :--- |
| Retrieval | `sentence-transformers`, [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), in-memory cosine search with PyTorch (no vector DB needed at ~40K × 1024) |
| Reranking | Cross-encoder [ALJIACHI/Mizan-Rerank-v3-Turbo](https://huggingface.co/ALJIACHI/Mizan-Rerank-v3-Turbo) (ModernBERT) |
| Fine-tuning | [`laya`](https://pypi.org/project/laya/) decision models (mmBERT encoder), PyTorch, DDP/`torchrun`-ready training notebook, scikit-learn metrics |
| LLMs (optional) | Google Gemini (`google-genai`), OpenRouter (GPT-4o, DeepSeek, Claude, JEV Decisions API), structured JSON outputs with Pydantic |
| App | Gradio (tested on 6.17), custom HTML/CSS cards, RTL Arabic support, light/dark themes |
| Data & infra | pandas, Hugging Face Hub (dataset + model hosting, auto-download), Kaggle GPU notebooks, Google Colab |

## How It Works

```mermaid
flowchart TD
    Q["User question (any language)"] --> RW{{"Optional: query translation & rewrite<br/>(Gemini / OpenRouter)"}}
    RW --> M{"Search mode"}
    M -->|"Top X per scholar"| S1["Dense retrieval per scholar<br/>Qwen3-Embedding-0.6B"]
    M -->|"Top X overall"| S2["Dense retrieval over full corpus<br/>Qwen3-Embedding-0.6B"]
    S1 --> R["Cross-encoder reranking<br/>Mizan-Rerank-v3-Turbo"]
    S2 --> R
    R --> J{{"Relevance judge<br/>Fine-tuned Laya (local, default) | Gemini | OpenRouter"}}
    J --> CS{{"Optional: consensus<br/>(agree / partially agree / disagree)"}}
    J --> SM{{"Optional: comparative summary<br/>(Arabic)"}}
    CS --> O["Gradio UI<br/>verified answers first, per-stage timings, feedback"]
    SM --> O
```

**Search modes**

- **Per scholar**: retrieves and reranks the top X fatwas for *each* selected scholar, so you can compare how different scholars answer the same question.
- **Overall**: one ranked list across the whole corpus. Larger scholars (Ibn Baz has ~half the corpus) can dominate.

**Interchangeable components.** Each stage can be switched in the UI settings: judge provider (local Laya, Gemini, or any OpenRouter model), rewrite model, consensus and summary models. Each stage also has its own device setting (CPU/CUDA). The **Pipeline** tab shows how long each stage took.

## Results

### 1. Relevance Judge — v2 Best Model (`M6`)

The judge answers one question per candidate: *does this fatwa directly answer the user's question?* (`answers-it` / `does-not-answer`).

Our best model, **`M6` (`Base Laya + Clean 3-Teacher 20k, Unbalanced`)**, was fine-tuned from the base `laya-multilingual` model on 18,039 clean pairs (DeepSeek V4.1 Flash + MiniMax-M3.1 repaired + clean GPT-4o Mini) across both written fatwas and spoken YouTube transcripts, with post-training temperature calibration (`T = 1.53`). Below is its performance across **1,385 strictly unseen pairs** (no question shared with training), anchored by a **1,000-pair benchmark (Slice C)**.

**How Slice C was labeled:** by an LLM that is not one of the three teachers, reading each full answer. 878 pairs were labeled once; the 122 less certain ones got a second check. No scholar has reviewed the labels.

#### `M6` Performance Across All Benchmarks

| Benchmark Slice | Pairs | `M6 @ 0.50` *(Strict Precision)* | `M6 @ 0.30` *(Recommended)* | ROC-AUC | Gain vs v1 (`M0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Slice C — All pairs** | **1,000** | **85.6%** acc · **0.828** MF1 | **84.9%** acc · **0.830** MF1 *(83.4% rec / 85.5% spec)* | **0.919** | **+17.6 pp** acc · +0.155 MF1 |
| ↳ `C1` Written Scholars *(4 sources)* | 400 | 77.8% acc · 0.769 MF1 | 75.8% acc | **0.861** | **+16.3 pp** acc |
| ↳ `C2` Saleh Al-Fawzan *(YouTube ASR)* | 300 | 86.0% acc · **0.817** MF1 | **86.3%** acc | 0.925 | **+10.7 pp** acc |
| ↳ `C3` Aziz Farhan Al-Anazi *(Unseen YouTube OOD)* | 300 | **95.7%** acc · 0.930 MF1 *(42/42 hard neg rejected)* | **95.7%** acc *(91.8% rec / 96.7% spec)* | 0.982 | **+26.4 pp** acc |
| &emsp;&ensp;• Formal MSA queries | 200 | 95.5% acc · 0.925 MF1 | — | 0.982 | **+16.5 pp** acc |
| &emsp;&ensp;• Conversational Arabic queries | 100 | **96.0%** acc · 0.940 MF1 | — | **0.994** | **+46.0 pp** acc |
| **Slice A — `eval_100`** *(Hand-labeled Written, only 8 questions)* | 100 | 79.0% acc | **82.0%** acc | **0.938** | **+4.0 pp** acc · +0.066 AUC |
| **Slice B — YouTube 55 Qs** *(Easy-Neg Stress)* | 285 | 30/60 pos · **0/165 FP** | 34/60 pos · **0/165 FP** | 0.955 | −7 FPs *(7 → 0)*, but fewer positives found *(42 → 30 of 60 at 0.50)* |

> [!TIP]
> **Trade-off vs v1:** at `p = 0.50`, `M6` accepts far fewer wrong results than `M0` (specificity 91.2% vs 60.0%) but finds fewer of the real answers (recall 73.1% vs 86.0%). At `p = 0.30`, recall is back to 83.4%.
>
> **Operating point:** Missing a real answer is worse than showing one extra candidate, so **`p = 0.30`** is the recommended threshold for search — it reaches the highest Macro F1 (**0.830**, 83.4% recall, 85.5% specificity) while keeping **0/165 easy-negative false positives** and **95.7%** on unseen Sheikh Al-Anazi. This threshold was picked on Slice C itself, so its scores there are slightly optimistic; the one picked on validation data (0.52) gives 85.4% accuracy. At **`p = 0.50`**, `M6` prioritizes strictness (`91.2%` specificity, `83.2%` hard-negative rejection, `98.9%` unrelated rejection).

#### Full Experimentation Matrix (`M0`–`M8`, All 9 Models `@ p = 0.50`)

To validate every design decision — starting checkpoint (continual FT vs fresh base), teacher mix (DeepSeek vs MiniMax vs 3-Teacher 20k), and class balance (50/50 balanced vs full unbalanced) — we trained 8 controlled models on Kaggle T4×2 (experiment archive `ZenoAbderrahim/daleel-laya-v2-experiments`, currently private; winning model `M6` is live on the public [HF model repo](https://huggingface.co/ZenoAbderrahim/laya-multilingual-fatwa-relevance), with v1 archived under tag `v1`) and evaluated all 9 models (`M0`–`M8`) on the exact same unseen benchmarks:

| ID | Model Configuration | Slice C (1,000)<br/>Acc / MF1 / AUC | `C1` Written (400)<br/>Acc / AUC | `C2` Fawzan YT (300)<br/>Acc / AUC | `C3` Al-Anazi OOD (300)<br/>Acc / Hard-Neg | `C3` Conv.<br/>(100) | `eval_100`<br/>Acc / AUC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0` | v1 Baseline *(Old GPT-4o Mini, 70% empty answers)* | 68.0% / 0.673 / 0.831 | 61.5% / 0.756 | 75.3% / 0.846 | 69.3% / 38.1% | 50.0% | 75.0% / 0.872 |
| `M1` | Continual FT (`M0`) + DeepSeek 10k *(Balanced)* | 83.6% / 0.799 / 0.887 | 77.8% / 0.815 | 83.0% / 0.904 | 92.0% / 92.9% | 90.0% | 76.0% / 0.904 |
| `M2` | Continual FT (`M0`) + DeepSeek 10k *(Unbalanced)* | 83.6% / 0.789 / 0.898 | 75.5% / 0.812 | 83.7% / **0.926** | 94.3% / 97.6% | 96.0% | 75.0% / 0.930 |
| `M3` | Base Laya + DeepSeek 10k *(Balanced)* | 85.3% / 0.814 / 0.908 | 76.0% / 0.841 | **86.3%** / 0.918 | **96.7%** / **100%** | 98.0% | 79.0% / 0.916 |
| `M4` | Base Laya + DeepSeek 10k *(Unbalanced)* | 84.9% / 0.813 / 0.914 | 76.8% / 0.845 | 84.0% / 0.916 | **96.7%** / **100%** | **100.0%** | 75.0% / 0.930 |
| `M5` | Base Laya + Clean 3-Teacher 20k *(Balanced)* | 84.6% / 0.818 / 0.909 | **78.0%** / 0.843 | 83.7% / 0.922 | 94.3% / 92.9% | 93.0% | **81.0%** / 0.928 |
| **`M6`** | **Base Laya + Clean 3-Teacher 20k (Unbalanced)** *(Winner)* | **85.6% / 0.828 / 0.919** | 77.8% / **0.861** | 86.0% / 0.925 | 95.7% / **100%** | 96.0% | 79.0% / **0.938** |
| `M7` | Base Laya + MiniMax-M3.1 7k Written-Only *(Balanced)* | 59.3% / 0.593 / 0.811 | 65.0% / 0.791 | 67.0% / 0.841 | 44.0% / 26.2% | 30.0% | 76.0% / 0.866 |
| `M8` | Base Laya + MiniMax-M3.1 7k Written-Only *(Unbalanced)* | 79.0% / 0.768 / 0.876 | 72.2% / 0.814 | 81.3% / 0.892 | 85.7% / 71.4% | 73.0% | 70.0% / 0.893 |

**Key findings from the `M0`–`M8` ablation:**
- **Fresh base beat continual fine-tuning (`M3/M4 > M1/M2`):** Starting from base `laya-multilingual` outperformed continual FT on `M0` on Slice C overall and on both YouTube sets (on written fatwas alone, `M1` was slightly ahead at 77.8%), suggesting `M0`'s title-matching bias was better discarded than inherited.
- **3-Teacher 20k beat every single teacher (`M6 > M3/M4 > M7/M8`):** Blending high-recall MiniMax-M3.1, clean GPT-4o Mini `official`, and strict DeepSeek V4.1 with YouTube ASR gave the best Slice C accuracy, Macro F1, ROC-AUC, and PR-AUC (`0.847`). The accuracy lead over `M3` is small: 3 pairs out of 1,000.
- **Unbalanced beat balanced on ranking quality across all 4 pairs (`M2>M1`, `M4>M3`, `M6>M5`, `M8>M7`):** Keeping all hard negatives improved ROC-AUC and calibration across every single pair; threshold tuning (`p = 0.30`) then recovers most of the lost recall (73.1% → 83.4%).
- **YouTube ASR training generalized to a new scholar and to conversational questions:** Models exposed to Fawzan YouTube ASR (`M1`–`M6`) scored **92.0–96.7%** on unseen Sheikh Al-Anazi and **90–100%** on conversational Arabic, whereas written-only `M0` collapsed to **50.0%** and `M7`/`M8` dropped to **30–73%**.

Full methodology, training curves, error analysis, and per-class tables are documented in [docs/daleel-laya-v2-experimentation-report.md](docs/daleel-laya-v2-experimentation-report.md) and [experiments/laya_v2/README.md](experiments/laya_v2/README.md).

<details>
<summary>Historical v1 progression (Zero-shot Base → v1 M0 on the original 813-pair written split)</summary>

In v1, fine-tuning base `laya-multilingual` on 5,420 balanced written pairs lifted performance dramatically over zero-shot (evaluated on an 813-pair stratified split before v2's empty-answer audit and the 1,000-pair benchmark). That split was by pair, not by question, so the same question could be in both training and test, and these scores are optimistic:

| v1 Model | Training data | Accuracy | Recall (`answers-it`) | F1 (`answers-it`) | Median latency (GPU) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Base `laya-multilingual` (zero-shot) | none | 61.38% | 27.6% | 0.408 | 29 ms |
| v1 first iteration | 3,000 pairs, 250 questions | 81.55% | 68.0% | 0.776 | 30 ms |
| v1 `M0` ([HF `v1`](https://huggingface.co/ZenoAbderrahim/laya-multilingual-fatwa-relevance/tree/v1)) | 5,420 balanced pairs, 906 questions | 83.52% | 86.4% | 0.835 | 34 ms |

**Per-scholar v1 breakdown (first iteration → v1 `M0`):**

| Scholar | Test pairs | First iteration | v1 `M0` |
| :--- | :---: | :---: | :---: |
| Ibn Baz | 301 | 68.4% | **79.7%** |
| Ibn Uthaymeen | 158 | 80.4% | 79.1% |
| Al-Lajnah Ad-Da'imah | 127 | 89.8% | 83.5% |
| Abdullah al-Manee' | 79 | 98.7% | 94.9% |
| Saleh Al-Fawzan | 74 | 90.5% | **91.9%** |
| Abdulaziz Aal ash-Sheikh | 73 | 95.9% | 89.0% |
| Saleh bin Humaid | 1 | (too few samples) | (too few samples) |

</details>

### 2. Choosing the Teacher LLMs (v1 → v2)

This is a self-funded project, so teacher selection prioritized accuracy per dollar — and in v2, **free serverless reasoning models** via Packet.ai.

**v2 Teacher Benchmark (`eval_100`, binary `answers-it` vs `does-not-answer`, `$0` API cost).** MiniMax was scored on 96 of the 100 pairs and Kimi on 95; the pairs cover 8 questions, so small gaps mean little.

| v2 Teacher (Packet.ai) | Accuracy | Macro F1 | Pos Recall | Neg Specificity | Role in Clean 3-Teacher 20k |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MiniMax-M3.1-Flash** | **94.8%** | **0.947** | **89.1%** | **100.0%** | Repaired all 7,034 empty-answer v1 rows |
| **Kimi-K3-NVFP4** | 91.6% | 0.914 | 82.2% | **100.0%** | Validated high-precision frontier agreement |
| **DeepSeek V4.1 Flash (thinking ON)** | 91.0% | 0.909 | 81.6% | **100.0%** | Generated 10,000 new pairs (written + YouTube ASR) |
| DeepSeek V4.1 Flash (thinking OFF) | 85.0% | 0.846 | 69.4% | 100.0% | Baseline proving thinking adds +12.2 pp recall |

<details>
<summary>v1 Teacher Screening (7 low-cost judges on 100 hand-labeled candidates, 3-class)</summary>

Before generating v1 labels, I hand-labeled 100 candidates (14–16 per scholar) and benchmarked seven LLM judges against them ([`notebooks/04_evaluation_and_benchmarking.ipynb`](notebooks/04_evaluation_and_benchmarking.ipynb)):

| Judge | Accuracy | Macro F1 | Projected cost per 10K labels |
| :--- | :---: | :---: | :---: |
| **GPT-4o Mini** | **89%** | **0.823** | $0.78 |
| Gemini 3.5 Flash Lite | 80% | 0.759 | $2.76 |
| DeepSeek Flash v4.1 | 79% | 0.756 | $2.88 |
| Claude Haiku 5.5 | 77% | 0.742 | $2.37 |
| JEV Decision Engine | 76% | 0.710 | $0.32 |
| Gemini 2.5 Flash | 79% | 0.640 | $2.67 |
| Base Laya (local, zero-shot) | 49% | 0.393 | $0.00 |

GPT-4o Mini was the v1 teacher (~$1.10 for 10,044 pairs). Its 2,996 clean `official` rows (those with full answer bodies) were preserved into the v2 Clean 3-Teacher 20k bundle.

</details>

### 3. Reranker upgrade: Mizan V2 → v3-Turbo

The app first used `Mizan-Rerank-V2`. I scored the same **10,030 pairs** with both rerankers, using the full answers and the app's length limits (1,024 tokens for V2, 2,048 for v3-Turbo). The results cover the **753 questions** that have both fatwas that answer them and fatwas that do not:

| Metric | Qwen3 embedder only | Mizan-Rerank-V2 | **Mizan-Rerank-v3-Turbo** |
| :--- | :---: | :---: | :---: |
| Hit@1 | 74.4% | 77.0% | **82.2%** |
| Hit@3 | 91.2% | 92.6% | **95.0%** |
| MRR | 0.834 | 0.858 | **0.889** |
| MAP | 0.768 | 0.806 | **0.844** |
| NDCG@3 | 0.744 | 0.784 | **0.833** |
| NDCG@10 | 0.847 | 0.871 | **0.898** |
| ROC-AUC | 0.833 | 0.900 | **0.917** |

- **v3-Turbo is better on every metric.** It puts a correct fatwa first 5.2 pp more often (95% interval: 2.1 to 8.3 pp).
- **It also wins in the app's per-scholar mode** (Hit@1 81.3% vs. 77.4%) **and on Slice C**, which another LLM labeled (97.9% vs. 94.1%, 186 questions; its candidates were chosen with v3-Turbo).
- **It is faster too:** 613 s vs. 766 s for the same 11,030 pairs on a GTX 1050.

The labels come from LLMs (GPT-4o Mini and MiniMax-M3.1), not scholars. This replaces an earlier run ([notebook 05](notebooks/05_kaggle_mizan_v3_turbo_rerank_and_benchmark_10k.ipynb)) made before the [empty-answer bug](#training-data-clean-3-teacher-20k-bundle-v2_clean_3teacher) was found, when 70% of the pairs had only a title. Script and results: [experiments/reranker_comparison](experiments/reranker_comparison/README.md).

### 4. Embedder query mode: raw vs. instruction-prompted

`Qwen/Qwen3-Embedding-0.6B` supports asymmetric query instructions (`prompt_name="query"` or custom `Instruct:` prefixes) while keeping corpus vectors raw. To see whether adding a query prompt improves Stage 1 retrieval without re-indexing, we tuned 8 prompt variants on 600 dev questions (`deepseek_10k`) and evaluated the top candidates across **41,689 indexed fatwas** (`39,646` written + `2,043` Fawzan YouTube) on two held-out sets (`YouTube 55` and `Slice C` `C1+C2`).

We kept **raw query encoding (no prompt)** in `daleel/retrieval.py` instead of enabling `prompt_name="query"` or a custom `Instruct:` prompt:
- **Overall retrieval wins with raw encoding:** On the unbiased `YouTube 55` benchmark (`fp32`), raw encoding beat `prompt_name="query"` on **Hit@20 (`87.3%` vs. `81.8%`, or 48 vs. 45 of the 55 questions)**, **Hit@5 (`67.3%` vs. `56.4%`)**, and **MRR (`0.583` vs. `0.532`)**, and led `Slice C` overall **Hit@1 (`70.0%` vs. `66.9%`)** and **MRR (`0.787` vs. `0.758`)**.
- **Why:** Corpus entries are embedded as `title — answer`, and fatwa titles are frequently phrased like questions, so raw queries align naturally with title wording. Query instructions push embeddings toward prose answer bodies—which nudged within-scholar YouTube `Hit@20` up (`94.5% → 98.2%` on `YT55`) and raised candidate-pool `AUC` (`0.819 → 0.840` on `Slice C`), but pulled written fatwas ahead of the true YouTube match in global search. Since `Mizan-Rerank-v3-Turbo` and `Laya` already handle answer discrimination downstream, preserving higher Stage 1 global recall (`Hit@20`) matters more.
- **How sure this is:** the held-out sets are small, and on the 600 dev questions the two were tied (MRR `0.887` vs. `0.888`). The script and results are in [experiments/embedder_query_prompt](experiments/embedder_query_prompt/README.md).

## Training Data: Clean 3-Teacher 20k Bundle (`v2_clean_3teacher`)

While scaling Daleel to spoken YouTube fatwas, we audited the original v1 CSV (`10,044` rows) and discovered a silent column-name bug: **7,048 rows (70.2%) had empty `answer_text`**, meaning v1 (`M0`) had been labeled and trained on titles alone for most of its data. Fixing this (14 rows were empty at the source and were dropped) produced the **20,030-pair Clean 3-Teacher** dataset behind `M6`:

| Source Pool | Rows | Domain | Labeling & Quality Controls |
| :--- | ---: | :--- | :--- |
| **DeepSeek V4.1 Flash** *(thinking ON)* | 10,000 | 7,160 written + **2,840 YouTube ASR** | 1,667 unseen questions retrieved via Qwen3 + Mizan v3-Turbo; strictly 1-question-per-call prompts (repaired 3,668 mixed-batch rows, lifting blind audit agreement to **93.3%**) |
| **MiniMax-M3.1-Flash** *(repaired)* | 7,034 | Written (7 scholars) | Restored full answer text from `multi_scholar_clean.csv` and re-labeled 1-question-per-call — fixing **950 label errors** (+813 recovered positives, −137 FPs) |
| **GPT-4o Mini** *(clean `official`)* | 2,996 | Written (7 scholars) | The 29.8% of v1 rows that originally contained complete answer text |
| **Total (`full_unbal` → `M6`)** | **20,030** | **17,190 written + 2,840 YouTube** | **90/10 strict question-level split** (`18,039` train / `1,991` val; `0` train/val or test overlap) |

<details>
<summary>How the original v1 5,420-pair dataset was built</summary>

1. **Questions**: 950 hand-curated jurisprudence questions in three batches: [250 broad](data/250_fatwa_relevance_questions.csv), [500 niche fiqh topics](data/500_fatwa_relevance_questions.csv), and [200 targeted at the three largest sources](data/200_big3_questions.csv).
2. **Candidate generation (9,000 pairs)** + **targeted expansion (+1,044 pairs)**: retrieved via Qwen3 + Mizan and labeled by GPT-4o Mini (`~$1.10` total).
3. **Hard-negative balancing**: kept all 2,606 positives + top 2,814 highest-scoring negatives → 5,420 pairs (48.1% pos / 51.9% neg, stratified 85/15 pair split).

</details>

## Corpus

| Scholar / institution | Arabic | Fatwas |
| :--- | :--- | ---: |
| Sheikh Abdulaziz ibn Baz | الشيخ عبد العزيز بن باز | 19,727 |
| Sheikh Muhammad ibn Saalih al-Uthaymeen | الشيخ محمد بن صالح العثيمين | 9,119 |
| Al-Lajnah Ad-Da'imah (Permanent Committee) | اللجنة الدائمة للبحوث العلمية والإفتاء | 9,086 |
| Sheikh Saleh Al-Fawzan | الشيخ صالح بن فوزان الفوزان | 1,714 |
| **Total indexed** | | **39,646** |

75 of the Ibn Baz entries have no answer text. The app leaves them out when it starts, so 39,571 of these fatwas are searchable.

Three smaller sources are also in the cleaned dataset but are **excluded from search**: Abdullah al-Manee' (233 fatwas), Abdulaziz Aal ash-Sheikh (135) and Saleh bin Humaid (48). With so few fatwas, they rarely contain an answer to a given question. They mostly added near-miss results and made the per-scholar mode noisy. They were still used when building and evaluating the judge (the v1 numbers above cover all seven sources; the v2 benchmark covers the four main ones plus YouTube). Re-enabling them is a one-line change to `INCLUDED_SCHOLARS` in `daleel/config.py`.

**Fatwas transcribed from YouTube.** On start, the app downloads every Hugging Face dataset tagged `daleel-fatwas`
whose owner is in `DALEEL_EXTRA_AUTHORS` (default `ZenoAbderrahim`; set it to `""` to turn this off). You can also
name repos directly in `DALEEL_EXTRA_DATASETS`. The tagged datasets are made by Tadqeeq's Kaggle notebook (Wahy-Transcriber repo,
`youtube_fatwas/`). Each one is its own scholar, such as **Saleh Al-Fawzan (YouTube)** and **Aziz Farhan Al-Anazi (YouTube)**, and each of its fatwas has a "Watch on YouTube"
button. Private datasets need `HF_TOKEN`. Hand-made folders in `data/extra/<name>/` (`clean.csv` + `embeddings.pt`)
also load; a video found twice is kept once.

Text cleaning is deliberately light: encoding repair, NFKC normalization, removal of scraping artifacts, and deduplication. There is no stemming and no diacritic stripping. Each fatwa is embedded as `title + answer` up to 1,024 tokens. 1,355 of the 40,062 fatwas (3.4%) are longer and get truncated for embedding only; the full text is always shown. The cleaned corpus and embeddings are published as a [Hugging Face dataset](https://huggingface.co/datasets/ZenoAbderrahim/binbaz_fatwas_rag).

## Quick Start

### Option A: Google Colab (no setup)

1. Open [`notebooks/02_run_on_colab.ipynb`](https://colab.research.google.com/github/AbderrahimZineddineEsi/daleel/blob/main/notebooks/02_run_on_colab.ipynb).
2. **Runtime → Change runtime type → T4 GPU**.
3. Optional: add `GEMINI_API_KEY` or `OPENROUTER_API_KEY` to **Colab Secrets** to enable the LLM features.
4. Run all cells. The app starts with a public `*.gradio.live` link.

### Option B: Run locally

```bash
git clone https://github.com/AbderrahimZineddineEsi/daleel.git
cd daleel
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # optional: add GEMINI_API_KEY / OPENROUTER_API_KEY
python app.py          # opens http://127.0.0.1:7860
```

On first launch, `app.py` downloads the corpus and embeddings (~170 MB) from the [Hugging Face dataset](https://huggingface.co/datasets/ZenoAbderrahim/binbaz_fatwas_rag) into `data/`. Without API keys, retrieval, reranking and the Laya judge all still work. Only rewrite, consensus and summary are disabled.

### Hardware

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

### CLI options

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

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests take a few seconds and need no GPU, model download, API key or corpus: the models are small fakes. They cover how a judge's or consensus model's answer is read, both search modes, the alignment of the corpus with its embeddings, saved feedback, escaping in the results page, and that the search engine works without the page. They do not measure search quality; the benchmarks above do.

## Repository Layout

```
app.py                      # starts the app
daleel/                     # the code: search engine, optional AI stages, web page (map in docs/architecture.md)
data/                       # curated question sets, human labels, benchmark predictions
docs/architecture.md        # pipeline stages and design decisions
docs/daleel-laya-v2-experimentation-report.md  # full Laya v2 experimentation report (M0–M8, 1k Slice C)
docs/benchmarks.md, docs/running.md  # full result tables; hardware and options
deploy/huggingface/         # the live demo
experiments/embedder_query_prompt/  # query prompt test for the embedder
experiments/reranker_comparison/     # Mizan V2 vs v3-Turbo
experiments/laya_v2/        # v2 notebooks, scripts, Kaggle logs, HF summaries, and Slice C evals
notebooks/
  01_clean_multi_scholar_datasets.ipynb           # cleaning + merging the 7 sources
  01_build_corpus_and_embeddings_kaggle.ipynb     # embedding the corpus on Kaggle GPUs
  01_kaggle_dataset_generation_and_labeling_*.ipynb  # candidate generation + GPT-4o Mini labeling
  02_kaggle_laya_eval_and_finetune_9k.ipynb       # zero-shot eval, fine-tuning, held-out test
  03_retrieval_evaluation_kaggle.ipynb            # early retrieval experiments (original vs rewritten queries)
  04_evaluation_and_benchmarking.ipynb            # human labeling UI + 7-judge LLM benchmark
  05_kaggle_mizan_v3_turbo_rerank_and_benchmark_10k.ipynb  # first reranker comparison (replaced)
  02_run_on_colab.ipynb                           # run the app on Colab
scripts/                    # question-set generators
tests/                      # automated tests (pytest)
archive/                    # earlier notebook iterations, kept for reference
```

## Limitations & Next Steps

- **LLM labels for both training and testing.** The training labels come from three teachers (DeepSeek V4.1, MiniMax-M3.1, GPT-4o Mini) and the 1,000-pair benchmark was labeled by another LLM. No question is shared between them, but no scholar has reviewed either. Only the small `eval_100` set was labeled by hand.
- **Written fatwas are the weakest group.** They are most of what the app searches, and the judge is 77.8% accurate on them, against 86.0% and 95.7% on the two YouTube sets.
- **Written corpus coverage is centered on four main sources.** Three smaller written sources are excluded by default (see [Corpus](#corpus)); additional scholars are now onboarded via Tadqeeq's YouTube ASR pipeline (`daleel-fatwas` HF datasets).
- **Next steps:** continue adding YouTube scholars via Tadqeeq, retrain on in-app thumbs up/down feedback, and extract verified Quran and Hadith citations inside answers.

## License & Disclaimer

MIT License, see [LICENSE](LICENSE).

This is a research and retrieval tool, not a source of religious rulings. Always check fatwas and AI-generated summaries against the original sources and consult qualified scholars.
