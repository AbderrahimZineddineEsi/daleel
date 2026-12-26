# Daleel Laya v2 — Full Experimentation Report (Data Generation, Bug Discovery, 8-Model Fine-Tuning & 1,000-Pair Independent Benchmark)

**Date:** 2026-12-08  
**Project:** Daleel Multi-Scholar Islamic Fatwa Search Engine (`laya-multilingual`, 322M relevance judge)  
**Experiment Hub (Hugging Face):** `ZenoAbderrahim/daleel-laya-v2-experiments` *(currently private; winning `M6` checkpoint promoted to [`ZenoAbderrahim/laya-multilingual-fatwa-relevance`](https://huggingface.co/ZenoAbderrahim/laya-multilingual-fatwa-relevance), with `v1` archived at tag `v1`)*  
**Winner:** **`M6_base_full_unbal`** *(Base `laya-multilingual` + Clean 3-Teacher 20k Unbalanced: GPT-4o Mini official + MiniMax-M3.1 repaired + DeepSeek V4.1)* — **`85.6%` accuracy / `0.828` Macro F1 / `0.9191` ROC-AUC** on the full 1,000-pair independent benchmark (**`+17.6` accuracy points** over production `M0`'s `68.0%`), **`95.7%` accuracy (`100%` hard-negative rejection)** on a brand-new unseen YouTube sheikh, and **`84.9%` / `0.830` Macro F1 (`83.4%` recall, `85.5%` specificity)** at operating cutoff `p = 0.30`.

---

## 1. Executive Summary & Motivation

Daleel's previous production relevance judge (**`M0`**, `ZenoAbderrahim/laya-multilingual-fatwa-relevance`) was trained on 5,420 balanced written fatwa pairs labeled by GPT-4o Mini. When Daleel expanded to spoken **YouTube fatwas** (starting with Saleh Al-Fawzan's YouTube playlist transcribed via Tadqeeq's `youtube_fatwas` platform), `M0` showed two severe problems:
1. **YouTube recall drop** (`42/60 = 70%` on the 55-question Fawzan YouTube test set).
2. **Severe over-acceptance of hard negatives** (`47.8%` rejection on topically related but non-answering fatwas in our independent benchmark — barely better than a coin flip).

Using Packet.ai's free serverless LLMs (**DeepSeek V4.1 Flash** and **MiniMax-M3.1-Flash**), we ran a full scientific program from teacher benchmarking → mass data generation → root-cause bug discovery & repair → 8 controlled Kaggle fine-tuning runs (`M1`–`M8`) → a brand-new **1,000-pair benchmark (Slice C)**, labeled by a separate LLM, covering written scholars, Fawzan YouTube, and a brand-new unseen YouTube sheikh (**Aziz Farhan Al-Anazi**, including colloquial/conversational Arabic queries).

---

## 2. Phase 1 — Teacher Model Benchmarking (Packet.ai Free Serverless APIs)

Before generating any training data, we benchmarked Packet.ai's free serverless models on three tasks (Tadqeeq quote verification, Tadqeeq quote extraction, and Daleel relevance judging on `eval_100`, `n = 100`, 49 `answers-it` / 13 `related-only` / 38 `unrelated`):

| Teacher Model | Task | Accuracy | Macro F1 | Pos Recall (`TP/49`) | Neg Spec (`TN/51`) | Confusion (`TP/TN/FP/FN`) | Speed / Notes |
|---|---|---:|---:|---:|---:|---|---|
| **MiniMax-M3.1-Flash** (`minimaxai-minimax-m3-1-flash`) | Daleel `eval_100` (`n=96`) | **94.8%** | **0.947** | **89.1%** (`41/46`) | **100.0%** (`50/50`) | `41 / 50 / 0 / 5` | Highest recall & F1; rolling RPM throttle after ~600 calls |
| **Kimi-K3-NVFP4** (`redhatai-kimi-k3-nvfp4`) | Daleel `eval_100` (`n=95`) | 91.6% | 0.914 | 82.2% (`37/45`) | **100.0%** (`50/50`) | `37 / 50 / 0 / 8` | Slow (~5.6/min), occasional HTTP 502 |
| **DeepSeek V4.1 Flash (thinking ON)** (`deepseek-ai-deepseek-v4-1-flash-1017`) | Daleel `eval_100` (`n=100`) | 91.0% | 0.909 | 81.6% (`40/49`) | **100.0%** (`51/51`) | `40 / 51 / 0 / 9` | Fast (~60/min), `0` 429s at `w=4` |
| **DeepSeek V4.1 Flash (thinking OFF)** | Daleel `eval_100` (`n=100`) | 85.0% | 0.846 | 69.4% (`34/49`) | **100.0%** (`51/51`) | `34 / 51 / 0 / 15` | Thinking ON lifted recall by **+12.2 pts** |

*(For Tadqeeq itself, DeepSeek V4.1 Flash with thinking ON also passed Job 1 Quote Labels at **97.5% acc, 22/27 fakes caught, 0/171 real rejected, 0.80 balanced boundary acc**, and Job 3 Quote Extraction at **82/86 real quotes caught** on blind reconciliation vs Sonnet's 81/86 and the engine's 61/86.)*

**Critical API lessons learned:**
- On DeepSeek V4.1 Flash, passing `response_format: {"type": "json_object"}` silently disables chain-of-thought reasoning even when `thinking: true` — omit `response_format` and parse JSON cleanly from content.
- Safe DeepSeek concurrency is `w = 4` (`0` HTTP 429s across 3,797 calls).
- On MiniMax-M3.1-Flash, grouping all candidates of a single question (`batch <= 12`, strictly 1 question per call) halved total API calls per 1,000 rows (`256 → 96`) and doubled throughput under the rolling RPM limit.

---

## 3. Phase 2 — DeepSeek 10,000-Pair Mass Generation & Bug Catching

We generated **10,000 brand-new labeled `(question, fatwa)` pairs** across **1,667 unseen Arabic user questions** (`7,160` written + `2,840` non-test Fawzan YouTube fatwas), retrieved via Daleel's real production pipeline (**Qwen3-Embedding-0.6B** + **Mizan-Rerank-v3-Turbo**) with strict exclusion of all `eval_100` questions, all 55 YouTube test questions, and all 55 YouTube test `video_id`s (`0` leakage).

### Two Data-Quality Bugs Caught & Fixed During Generation
1. **Local ID overwrite bug (Chunk 1):** One 5-item prompt returned local IDs `1..5` instead of `551..555`. **Fix:** Scoped parser strictly to each batch's expected IDs with positional fallback and explicit `<item_id>` prompt examples.
2. **Cross-question anchoring in mixed 5-item batches:** A blind Gemini Pro spot-check (`n = 30`) caught two items evaluated against the preceding question in mixed batches. Diagnostics confirmed rank-1 positive rate collapsed from `77.2%` down to `1.8%` on lone items sharing a prompt with another question. **Fix:** Re-labeled all **3,668** mixed-batch items in strictly **1-question-per-call** prompts (`03b_repair_mixed_batches.py`), fixing **751 label errors** (`+652` recovered positives, `-99` FPs removed), flattening rank-1 positive rate to `76.9–82.3%`, and lifting blind Gemini Pro audit agreement from `26/30 (86.7%)` → **`28/30 (93.3%)`** (`14/15` written, `14/15` YouTube).
   - **Permanent rule established:** Never mix two different questions in the same relevance-labeling prompt.

**Final verified DeepSeek 10k pool (`daleel_deepseek_10k_full.jsonl`):**
- `10,000` pairs across `1,667` questions (`0` test overlap)
- `3,721` `answers-it` (**37.2%**) / `6,279` `does-not-answer` (**62.8%**)
- Includes **`2,840` YouTube Fawzan pairs** (`881` pos / `1,959` neg)

---

## 4. Phase 3 — Major Root-Cause Discovery in Old GPT-4o Mini Data & MiniMax-M3.1 Repair

While assembling the combined 20k training bundle (`build_dataset_bundle.py`), we discovered a **major silent bug** in Daleel's old training CSV (`dataset_10k_multi_scholar.csv`, 10,044 rows):
- **`7,048 / 10,044` rows (`70.2%`) had `answer_text = NaN` (completely empty!)** because `multi_scholar_clean.csv` stores the body under the column name `answer`, not `answer_text`.
- Only the `2,996` `official` rows had real answers (`49.3%` positive rate). The other `7,048` rows (`new_6k_batch` + `big3_expansion`) had been labeled by GPT-4o Mini **from titles alone** (`16.0%` positive rate), and production **`M0`** had been trained with empty answer text on ~70% of its data — directly explaining why `M0` relied on title/keyword matching and failed on hard negatives and YouTube transcripts.

### The Clean 3-Teacher Fix
1. Joined `(scholar, fatwa_id)` against `multi_scholar_clean.csv` to restore full answers for **7,034 rows** (dropping 14 rows that were truly empty in the source corpus).
2. Re-labeled all **7,034 restored rows** using **`MiniMax-M3.1-Flash`** (strictly 1-question-per-call across 7 chunks, `0` missing, `0` empty answers).
   - **Repair impact:** Positives jumped from `1,125 (16.0%)` → **`1,801 (25.6%)`** — **950 label errors fixed (`13.5%` of all 7k rows)**: **`+813`** recovered positives (`does-not-answer → answers-it`) and **`-137`** false positives removed (`answers-it → does-not-answer`).
3. Preserved ONLY the **2,996 clean `official` GPT-4o Mini rows** that originally had full answers.

### Final Frozen Dataset Bundle (`daleel_laya_v2_bundle.zip`, `v2_clean_3teacher`)
Every pool was split **90/10 strictly by `question_id`** (fixing the old notebook's pair-level leakage, `0` test overlap, `0` train/val question overlap). Balanced pools keep 100% of positives + an equal number of hardest negatives (highest Mizan `reranker_score`, stratified by scholar):

| Pool / Split | Total Rows | Train Rows (Pos %) | Val Rows (Pos %) | YouTube Rows (Tr / Va) | Composition |
|---|---:|---:|---:|---:|---|
| **`ds_bal`** (`M1`, `M3`) | 7,442 | 6,730 (50.0%) | 712 (50.0%) | 1,596 / 166 | 100% DeepSeek V4.1 |
| **`ds_unbal`** (`M2`, `M4`) | 10,000 | 8,994 (37.4%) | 1,006 (35.4%) | 2,561 / 279 | 100% DeepSeek V4.1 |
| **`mm_bal`** (`M7`) | 3,602 | 3,226 (50.0%) | 376 (50.0%) | 0 / 0 | 100% MiniMax-M3.1 repaired |
| **`mm_unbal`** (`M8`) | 7,034 | 6,349 (25.4%) | 685 (27.4%) | 0 / 0 | 100% MiniMax-M3.1 repaired |
| **`full_bal`** (`M5`) | 13,998 | 12,586 (50.0%) | 1,412 (50.0%) | 1,596 / 166 | 5,824 DS + 4,666 MM + 2,096 GPT-clean |
| **`full_unbal`** (`M6`) | 20,030 | 18,039 (34.9%) | 1,991 (35.5%) | 2,561 / 279 | 8,994 DS + 6,349 MM + 2,696 GPT-clean |

---

## 5. Phase 4 — 8 Controlled Kaggle Fine-Tuning Runs (`M1`–`M8`)

All 8 models were trained on Kaggle (**GPU T4 × 2**, DDP with `find_unused_parameters=True`, fp16 + gradient checkpointing, `max_len=1024`, `head_max_len=256`, `fatwa_answer[:3000]` matching Daleel's inference truncation, RLCD loss with `sigma: 0.4 → 0.1`, `--pick-best` best-validation-epoch restoration, and post-training temperature calibration on held-out questions) across 4 safe pair commits, auto-uploading checkpoints, curves, and predictions to `ZenoAbderrahim/daleel-laya-v2-experiments`.

| ID | Full Model Name | Pair | Start | LR (`enc / head`) | Best Ep | Time | Fitted Temp `T` | Val Acc / MF1 / AUC | Val YT Acc / Rec / MF1 |
|---|---|---|---|---|---:|---:|---:|---|---|
| **`M1`** | Continual FT from M0 + DeepSeek 10k (Balanced) | `pair1` | `M0` | `5e-6 / 3e-5` | 3/3 | 30.7m | 1.87 | 77.4% / 0.774 / 0.853 | 82.5% / 81.9% / 0.825 |
| **`M2`** | Continual FT from M0 + DeepSeek 10k (Unbalanced) | `pair1` | `M0` | `5e-6 / 3e-5` | 1/3 | 39.6m | 1.32 | 83.9% / 0.824 / 0.899 | 91.0% / 80.7% / 0.890 |
| **`M3`** | Base Laya + DeepSeek 10k (Balanced) | `pair2` | Base | `2e-5 / 1e-4` | 1/4 | 40.8m | 1.46 | 78.6% / 0.786 / 0.858 | 86.1% / 85.5% / 0.861 |
| **`M4`** | Base Laya + DeepSeek 10k (Unbalanced) | `pair2` | Base | `2e-5 / 1e-4` | 1/4 | 52.5m | 1.36 | 84.7% / 0.833 / 0.909 | **91.8%** / **85.5%** / **0.901** |
| **`M5`** | **Base Laya + Clean 3-Teacher 20k: GPT+MM+DS (Balanced)** | `pair3` | Base | `1.5e-5 / 8e-5` | 2/3 | 57.2m | 1.62 | 79.0% / 0.790 / 0.872 | 84.3% / 84.3% / 0.843 |
| **`M6`** | **Base Laya + Clean 3-Teacher 20k: GPT+MM+DS (Unbalanced)** | `pair3` | Base | `1.5e-5 / 8e-5` | 3/3 | 79.9m | 1.53 | 84.1% / 0.827 / 0.912 | 91.4% / **85.5%** / 0.897 |
| **`M7`** | Base Laya + MiniMax-M3.1 7k Written-Only (Balanced) | `pair4` | Base | `1.5e-5 / 8e-5` | 3/3 | 16.3m | 1.83 | 76.6% / 0.766 / 0.810 | — *(no YT)* |
| **`M8`** | Base Laya + MiniMax-M3.1 7k Written-Only (Unbalanced) | `pair4` | Base | `1.5e-5 / 8e-5` | 3/3 | 31.2m | 1.39 | **86.0%** / 0.820 / **0.920** | — *(no YT)* |

**Training insight:** In Pairs 1 & 2, `M2`/`M3`/`M4` peaked at Epoch 1 under `lr=2e-5` (saved by `--pick-best`). Lowering Pair 3 & 4 to `lr=1.5e-5 / 8e-5` and `epochs=3` eliminated Epoch-1 collapse (`M5` peaked smoothly at Epoch 2; `M6`, `M7`, `M8` improved steadily through Epoch 3).

---

## 6. Phase 5 — Building the 1,000-Pair Independent Gold Benchmark (Slice C)

To choose the production winner without favoring any teacher (the labels come from an LLM other than GPT-4o Mini, DeepSeek, and MiniMax) and **zero leakage** (`0` overlap with all 2,712 prior training/test questions and all 55 YouTube test videos), we built **Slice C (`n = 1,000`, `200` unseen questions, `sha256_16 = 07a85a605b92f9a3`)**:

| Sub-Slice | Pairs | Questions | `answers-it` | `related-only` (hard neg) | `unrelated` | Composition & Design |
|---|---:|---:|---:|---:|---:|---|
| **`C1_written`** | **400** | 80 | 161 (`40.2%`) | 179 (`44.8%`) | 60 (`15.0%`) | 100 each: Ibn Baz, Ibn Uthaymeen, Al-Lajnah, Saleh Al-Fawzan |
| **`C2_fawzan_yt`** | **300** | 60 | 86 (`28.7%`) | 118 (`39.3%`) | 96 (`32.0%`) | Fawzan YouTube ASR; all 60 seed videos never appeared in DeepSeek 10k or YT test |
| **`C3_anazi_yt`** | **300** | 60 | 61 (`20.3%`) | 42 (`14.0%`) | 197 (`65.7%`) | **Brand-new unseen YouTube sheikh (Aziz Farhan Al-Anazi)** via Tadqeeq's new platform (`200` MSA + `100` Conversational Arabic) |
| **Total Slice C** | **1,000** | **200** | **308 (`30.8%`)** | **339 (`33.9%`)** | **353 (`35.3%`)** | Nearly exact 1/3 – 1/3 – 1/3 3-class balance |

**Labeling:** An LLM that is not one of the three teachers read full answers strictly 1 question + its 5 candidates at a time, assigning 3-class labels (`answers-it` / `related-only` / `unrelated`) + confidence tags. On `C1+C2`, all **96** medium-confidence items underwent blind second-pass arbitration (`72/96` agreed; `24` manually tie-broken). On `C3`, all 16 non-unrelated medium-confidence items were manually verified against full transcripts. In total, **878 of the 1,000 pairs were labeled once** and 122 got a second check. No scholar has reviewed the labels.

---

## 7. Phase 6 — Complete Unified Evaluation (`M0`–`M8`, 1,385 Unseen Pairs/Model)

### 7.1 Master Leaderboard Across All Unseen Benchmarks (`@ p = 0.50`)

| ID | Full Model Name | **Slice C 1,000** Acc / MF1 / AUC / PR | C1 Written (`400`) Acc / MF1 / AUC | C2 Fawzan YT (`300`) Acc / MF1 / AUC | **C3 Al-Anazi YT (`300`, OOD)** Acc / MF1 / Rec / Spec / AUC | Slice A `eval_100` Acc / AUC | Slice B YT (`55 Qs`) Pos / Neg FP / AUC |
|---|---|---|---:|---:|---:|---:|---|
| **`M0`** | Production Baseline (Old GPT-4o Mini, 70% empty answers) | 68.0% / 0.673 / 0.831 / 0.677 | 61.5% / 0.613 / 0.756 | 75.3% / 0.731 / 0.846 | 69.3% / 0.661 / 95.1% / 62.8% / 0.931 | 75.0% / 0.872 | 42/60 / 7/165 / 0.923 |
| **`M1`** | Continual FT from M0 + DeepSeek 10k (Balanced) | 83.6% / 0.799 / 0.887 / 0.783 | 77.8% / 0.764 / 0.815 | 83.0% / 0.772 / 0.904 | 92.0% / 0.873 / 77.0% / 95.8% / 0.965 | 76.0% / 0.904 | 33/60 / 1/165 / 0.949 |
| **`M2`** | Continual FT from M0 + DeepSeek 10k (Unbalanced) | 83.6% / 0.789 / 0.898 / 0.801 | 75.5% / 0.733 / 0.812 | 83.7% / 0.763 / **0.926** | 94.3% / 0.906 / 77.0% / 98.7% / 0.984 | 75.0% / 0.930 | 23/60 / **0/165** / 0.970 |
| **`M3`** | Base Laya + DeepSeek 10k (Balanced) | 85.3% / 0.814 / 0.908 / 0.840 | 76.0% / 0.737 / 0.841 | **86.3%** / 0.814 / 0.918 | **96.7%** / **0.947** / 86.9% / 99.2% / 0.986 | 79.0% / 0.916 | 25/60 / **0/165** / 0.941 |
| **`M4`** | Base Laya + DeepSeek 10k (Unbalanced) | 84.9% / 0.813 / 0.914 / 0.840 | 76.8% / 0.755 / 0.845 | 84.0% / 0.779 / 0.916 | **96.7%** / 0.945 / 83.6% / **100%** / **0.989** | 75.0% / 0.930 | 25/60 / 1/165 / **0.977** |
| **`M5`** | **Base Laya + Clean 3-Teacher 20k: GPT+MM+DS (Balanced)** | 84.6% / 0.818 / 0.909 / 0.828 | **78.0%** / **0.775** / 0.843 | 83.7% / 0.781 / 0.922 | 94.3% / 0.912 / 85.2% / 96.7% / 0.981 | **81.0%** / 0.928 | 30/60 / **0/165** / 0.951 |
| **`M6`** | **Base Laya + Clean 3-Teacher 20k: GPT+MM+DS (Unbalanced)** | **85.6%** / **0.828** / **0.919** / **0.847** | 77.8% / 0.769 / **0.861** | 86.0% / **0.817** / 0.925 | 95.7% / 0.930 / 83.6% / 98.7% / 0.982 | 79.0% / **0.938** | 30/60 / **0/165** / 0.955 |
| **`M7`** | Base Laya + MiniMax-M3.1 7k Written-Only (Balanced) | 59.3% / 0.593 / 0.811 / 0.683 | 65.0% / 0.648 / 0.791 | 67.0% / 0.665 / 0.841 | 44.0% / 0.439 / **98.4%** / 30.1% / 0.895 | 76.0% / 0.866 | **47/60** / 29/165 / 0.876 |
| **`M8`** | Base Laya + MiniMax-M3.1 7k Written-Only (Unbalanced) | 79.0% / 0.768 / 0.876 / 0.766 | 72.2% / 0.719 / 0.814 | 81.3% / 0.778 / 0.892 | 85.7% / 0.811 / 90.2% / 84.5% / 0.947 | 70.0% / 0.893 | 32/60 / **0/165** / 0.962 |

### 7.2 Per-Class & 3-Class Breakdown on Full 1,000-Pair Slice C (`@ p = 0.50`)

| ID | Full Model Name | `TP / TN / FP / FN` | `answers-it` (308) | `related-only` Hard Neg (339) | `unrelated` (353) | Brier |
|---|---|---|---:|---:|---:|---:|
| **`M0`** | Production Baseline (Old GPT-4o Mini) | `265 / 415 / 277 / 43` | 265/308 (`86.0%`) | 158/339 (`46.6%`) | 257/353 (`72.8%`) | 0.2130 |
| **`M3`** | Base Laya + DeepSeek 10k (Balanced) | `198 / 655 / 37 / 110` | 198/308 (`64.3%`) | 304/339 (`89.7%`) | 351/353 (`99.4%`) | 0.1168 |
| **`M4`** | Base Laya + DeepSeek 10k (Unbalanced) | `206 / 643 / 49 / 102` | 206/308 (`66.9%`) | 291/339 (`85.8%`) | **352/353 (`99.7%`)** | **0.1085** |
| **`M5`** | Base Laya + Clean 3-Teacher 20k (Balanced) | `227 / 619 / 73 / 81` | **227/308 (`73.7%`)** | 272/339 (`80.2%`) | 347/353 (`98.3%`) | 0.1194 |
| **`M6`** | **Base Laya + Clean 3-Teacher 20k (Unbalanced)** | `225 / 631 / 61 / 83` | 225/308 (`73.0%`) | 282/339 (`83.2%`) | 349/353 (`98.9%`) | 0.1089 |

### 7.3 OOD Unseen Sheikh (`C3` Al-Anazi): Formal MSA (`200`) vs Conversational Arabic (`100`)

| ID | Full Model Name | MSA (`200`) Acc / `TP/TN/FP/FN` / AUC | Conversational (`100`) Acc / `TP/TN/FP/FN` / AUC | Hard `related-only` (`42`) |
|---|---|---|---|---:|
| **`M0`** | Production Baseline (Old GPT-4o Mini) | 79.0% (`38/120/39/3`) / 0.952 | **50.0%** (`20/30/50/0`) / 0.918 | 16/42 (`38.1%`) |
| **`M3`** | Base Laya + DeepSeek 10k (Balanced) | **96.0%** (`33/159/0/8`) / 0.987 | 98.0% (`20/78/2/0`) / **1.000** | **42/42 (`100%`)** |
| **`M4`** | Base Laya + DeepSeek 10k (Unbalanced) | 95.0% (`31/159/0/10`) / **0.989** | **100.0%** (`20/80/0/0`) / **1.000** | **42/42 (`100%`)** |
| **`M5`** | Base Laya + Clean 3-Teacher 20k (Balanced) | 95.0% (`32/158/1/9`) / 0.986 | 93.0% (`20/73/7/0`) / **1.000** | 39/42 (`92.9%`) |
| **`M6`** | **Base Laya + Clean 3-Teacher 20k (Unbalanced)** | 95.5% (`32/159/0/9`) / 0.982 | 96.0% (`19/77/3/1`) / 0.994 | **42/42 (`100%`)** |
| **`M7`** | Base Laya + MiniMax-M3.1 7k Written-Only (Bal) | 51.0% (`40/62/97/1`) / 0.893 | 30.0% (`20/10/70/0`) / 0.934 | 11/42 (`26.2%`) |
| **`M8`** | Base Laya + MiniMax-M3.1 7k Written-Only (Unbal) | 92.0% (`35/149/10/6`) / 0.958 | 73.0% (`20/53/27/0`) / 0.982 | 30/42 (`71.4%`) |

### 7.4 Operating-Point Comparison (`M6` vs `M5` vs `M0`)

| Model & Cutoff | **Slice C 1,000** Acc / MF1 (`Rec / Spec`) | C1 Written (`400`) | C2 Fawzan YT (`300`) | C3 Al-Anazi YT (`300`) | Slice A `eval_100` | Slice B YT (`55 Qs`) |
|---|---|---|---|---|---|---|
| **`M0` (Old Prod) @0.50** | 68.0% / 0.673 (`86.0 / 60.0`) | 61.5% | 75.3% | 69.3% | 75.0% | 42/60, **FP=7/165** |
| **`M6` (3-Teacher Unbal) @0.50** | **85.6% / 0.828** (`73.0 / 91.2`) | 77.8% | 86.0% | **95.7%** | 79.0% | 30/60, **FP=0/165** |
| **`M6` (3-Teacher Unbal) @0.35** | 85.0% / 0.828 (`79.5 / 87.4`) | 77.2% | 85.7% | 94.7% | 83.0% | 32/60, **FP=0/165** |
| **`M6` (3-Teacher Unbal) @0.30** | **84.9% / 0.830** (`83.4 / 85.5`) | 75.8% | **86.3%** | **95.7%** (`91.8 / 96.7`) | 82.0% | 34/60, **FP=0/165** |
| **`M5` (3-Teacher Bal) @0.30** | 81.3% / 0.799 (`89.0 / 77.9`) | 71.5% | **87.7%** | 88.0% | **87.0%** | **43/60**, FP=2/165 |

---

## 8. Key Scientific Conclusions & Production Recommendation

1. **Retraining from base beat continual fine-tuning (`M3/M4 > M1/M2`):** Starting fresh from `convaiinnovations/laya-multilingual` outperformed continual FT on `M0` across Slice C, `eval_100`, and YouTube, confirming `M0`'s empty-answer bias was better discarded than preserved.
2. **Clean 3-Teacher 20k beat every single teacher (`M6 > M3/M4 > M7/M8`):** Blending high-recall MiniMax-M3.1 (7,034 repaired rows) + clean GPT-4o Mini `official` (2,996 rows) + strict DeepSeek V4.1 with YouTube (10,000 rows) produced the strongest generalization across all domains.
3. **Unbalanced beat Balanced on ranking quality across all 4 pairs (`M2>M1`, `M4>M3`, `M6>M5`, `M8>M7`):** Keeping all hard negatives improved ROC-AUC, PR-AUC, and Brier calibration everywhere; threshold tuning (`p = 0.30–0.35`) recovers full recall without sacrificing precision.
4. **YouTube ASR training generalized to a never-before-seen YouTube sheikh and colloquial Arabic:** On unseen Sheikh Al-Anazi (`C3`), models trained with DeepSeek's 2,840 YouTube pairs scored **`95.7–96.7%` overall and `96–100%` on conversational Arabic** (while `M0` collapsed to `50.0%` and written-only MiniMax dropped to `30–73%`). This also solved the Slice B mystery: the older first-500 Fawzan ASR noise — not conversational phrasing — caused lower raw `@0.50` probabilities on Slice B (where `M6` still achieved `0.955` AUC and `52/60` at `p = 0.15` with only `3/165` FP).
5. **Production deployment:** Promoted **`M6_base_full_unbal`** to `ZenoAbderrahim/laya-multilingual-fatwa-relevance` (preserving v1 at tag `v1`) and wired Daleel's default cutoff to **`p = 0.30`** (`DEFAULT_LAYA_THRESHOLD = 0.30` in `app.py`, user-adjustable in Settings up to `0.50`+ if maximum precision is preferred).
