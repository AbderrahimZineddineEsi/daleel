# Daleel Laya v2 — Unified Unseen Benchmark Report (`M0`–`M8`)

Date: 2026-12-07. All 9 models evaluated on the **exact same 3 unseen gold benchmarks** (`1,085` inferences per model, zero leakage):
- **Slice A (`eval_100`, `n=100`, 8 Qs):** Existing written gold (`49` `answers-it`, `13` `related-only`, `38` `unrelated`).
- **Slice B (YouTube 55 Qs, `n=285`):** Exact `eval_youtube_judge.py` spec (`60` positives × `app_label`/`plain_label` + `165` easy negatives).
- **Slice C (New LLM-Labeled Set, 96 less certain pairs checked twice, `n=700`, 140 unseen Qs):**
  - **C1 Written (`n=400`, 80 Qs):** `161` `answers-it`, `179` `related-only`, `60` `unrelated` (100 each: Ibn Baz, Ibn Uthaymeen, Al-Lajnah, Saleh Al-Fawzan).
  - **C2 Fawzan YouTube (`n=300`, 60 Qs):** `86` `answers-it`, `118` `related-only`, `96` `unrelated` (all 60 seed videos never appeared in training or test).

---

## 1. Master Leaderboard at Default Cutoff (`p = 0.50`)

| ID | Full Model Name | Slice C All (700) Acc / MF1 / AUC | Slice C1 Written (400) Acc / Rec / Spec / AUC | Slice C2 YouTube (300) Acc / Rec / Spec / AUC | Slice A `eval_100` (100) Acc / MF1 / AUC | Slice B YT (55 Qs) Pos (`app`/`plain`) / Neg FP / AUC |
|---|---|---|---:|---:|---:|---|
| **`M0`** | Production Baseline (Old GPT-4o Mini, 70% empty answers) | 67.4% / 0.672 / 0.7974 | 61.5% / 85.1% / 45.6% / 0.7556 | 75.3% / 81.4% / 72.9% / 0.8462 | 75.0% / 0.749 / 0.8715 | 42/60 (`42`) / 7/165 / 0.9229 |
| **`M1`** | Continual FT from M0 + DeepSeek 10k (Balanced) | 80.0% / 0.772 / 0.8543 | 77.8% / 67.1% / 84.9% / 0.8147 | 83.0% / 57.0% / 93.5% / 0.9038 | 76.0% / 0.745 / 0.9036 | 33/60 (`35`) / 1/165 / 0.9489 |
| **`M2`** | Continual FT from M0 + DeepSeek 10k (Unbalanced) | 79.0% / 0.749 / 0.8619 | 75.5% / 57.8% / 87.5% / 0.8123 | 83.7% / 48.8% / **97.7%** / **0.9259** | 75.0% / 0.736 / 0.9300 | 23/60 (`27`) / **0/165** / 0.9699 |
| **`M3`** | Base Laya + DeepSeek 10k (Balanced) | 80.4% / 0.769 / 0.8769 | 76.0% / 57.8% / **88.3%** / 0.8405 | **86.3%** / 60.5% / 96.7% / 0.9182 | 79.0% / 0.782 / 0.9156 | 25/60 (`25`) / **0/165** / 0.9410 |
| **`M4`** | Base Laya + DeepSeek 10k (Unbalanced) | 79.9% / 0.769 / 0.8768 | 76.8% / 67.1% / 83.3% / 0.8452 | 84.0% / 54.6% / 95.8% / 0.9161 | 75.0% / 0.736 / 0.9302 | 25/60 (`26`) / 1/165 / **0.9770** |
| **`M5`** | **Base Laya + Clean 3-Teacher 20k (Balanced)** | 80.4% / 0.784 / 0.8771 | **78.0%** / 77.6% / 78.2% / 0.8433 | 83.7% / 58.1% / 93.9% / 0.9219 | **81.0%** / **0.807** / 0.9278 | 30/60 (`32`) / **0/165** / 0.9513 |
| **`M6`** | **Base Laya + Clean 3-Teacher 20k (Unbalanced)** | **81.3%** / **0.792** / **0.8880** | 77.8% / 73.3% / 80.8% / **0.8610** | 86.0% / 65.1% / 94.4% / 0.9246 | 79.0% / 0.784 / **0.9380** | 30/60 (`31`) / **0/165** / 0.9554 |
| **`M7`** | Base Laya + MiniMax-M3.1 7k Written-Only (Balanced) | 65.9% / 0.658 / 0.8113 | 65.0% / **89.4%** / 48.5% / 0.7911 | 67.0% / **95.3%** / 55.6% / 0.8408 | 76.0% / 0.758 / 0.8655 | **47/60** (`47`) / 29/165 / 0.8763 |
| **`M8`** | Base Laya + MiniMax-M3.1 7k Written-Only (Unbalanced) | 76.1% / 0.748 / 0.8492 | 72.2% / 76.4% / 69.5% / 0.8139 | 81.3% / 72.1% / 85.0% / 0.8920 | 70.0% / 0.682 / 0.8930 | 32/60 (`33`) / **0/165** / 0.9616 |

---

## 2. Per-Class & 3-Class Breakdown on Slice C (`n = 700` @ `p = 0.50`)

| ID | Full Model Name | `TP / TN / FP / FN` | `answers-it` (247) | `related-only` hard neg (297) | `unrelated` (156) | PR-AUC | Brier |
|---|---|---|---:|---:|---:|---:|---:|
| **`M0`** | Production Baseline (Old GPT-4o Mini) | `207 / 265 / 188 / 40` | 207/247 (83.8%) | 142/297 (47.8%) | 123/156 (78.8%) | 0.6528 | 0.2170 |
| **`M1`** | Continual FT M0 + DeepSeek 10k (Bal) | `157 / 403 / 50 / 90` | 157/247 (63.6%) | 249/297 (83.8%) | 154/156 (98.7%) | 0.7539 | 0.1493 |
| **`M2`** | Continual FT M0 + DeepSeek 10k (Unbal) | `135 / 418 / 35 / 112` | 135/247 (54.7%) | **264/297 (88.9%)** | 154/156 (98.7%) | 0.7626 | 0.1467 |
| **`M3`** | Base Laya + DeepSeek 10k (Bal) | `145 / 418 / 35 / 102` | 145/247 (58.7%) | 262/297 (88.2%) | **156/156 (100%)** | 0.8044 | 0.1396 |
| **`M4`** | Base Laya + DeepSeek 10k (Unbal) | `155 / 404 / 49 / 92` | 155/247 (62.8%) | 249/297 (83.8%) | 155/156 (99.4%) | 0.8013 | 0.1368 |
| **`M5`** | **Base Laya + Clean 3-Teacher 20k (Bal)** | `175 / 388 / 65 / 72` | 175/247 (70.9%) | 233/297 (78.5%) | 155/156 (99.4%) | 0.7960 | 0.1415 |
| **`M6`** | **Base Laya + Clean 3-Teacher 20k (Unbal)** | `174 / 395 / 58 / 73` | 174/247 (70.4%) | 240/297 (80.8%) | 155/156 (99.4%) | **0.8182** | **0.1349** |
| **`M7`** | Base Laya + MiniMax-M3.1 7k (Bal) | `226 / 235 / 218 / 21` | **226/247 (91.5%)** | 114/297 (38.4%) | 121/156 (77.6%) | 0.7027 | 0.2182 |
| **`M8`** | Base Laya + MiniMax-M3.1 7k (Unbal) | `185 / 348 / 105 / 62` | 185/247 (74.9%) | 199/297 (67.0%) | 149/156 (95.5%) | 0.7410 | 0.1568 |

---

## 3. Threshold Operating Points for Top Contenders (`M5` & `M6` vs `M0`)

| Model & Cutoff | Slice A `eval_100` (100) | Slice B YouTube 55 Qs | Slice C1 Written (400) | Slice C2 YouTube (300) | Slice C All (700) |
|---|---|---|---|---|---|
| **`M0` (Old Production) @0.50** | 75.0% / 0.749 (`r69.4 / s80.4`) | 42/60, **FP=7/165** | 61.5% / 0.613 (`r85.1 / s45.6`) | 75.3% / 0.731 (`r81.4 / s72.9`) | 67.4% / 0.672 (`r83.8 / s58.5`) |
| **`M6` (3-Teacher Unbal) @0.50** | 79.0% / 0.784 (`r63.3 / s94.1`) | 30/60, **FP=0/165** | 77.8% / 0.769 (`r73.3 / s80.8`) | 86.0% / 0.817 (`r65.1 / s94.4`) | **81.3% / 0.792** (`r70.4 / s87.2`) |
| **`M6` (3-Teacher Unbal) @0.35** | 83.0% / 0.828 (`r73.5 / s92.2`) | 32/60, **FP=0/165** | 77.2% / 0.769 (`r80.7 / s74.9`) | 85.7% / 0.823 (`r73.3 / s90.7`) | **80.9% / 0.795** (`r78.1 / s82.3`) |
| **`M6` (3-Teacher Unbal) @0.30** | 82.0% / 0.818 (`r73.5 / s90.2`) | 34/60, **FP=0/165** | 75.8% / 0.755 (`r82.6 / s71.1`) | 86.3% / 0.836 (`r79.1 / s89.3`) | 80.3% / 0.792 (`r81.4 / s79.7`) |
| **`M5` (3-Teacher Bal) @0.50** | 81.0% / 0.807 (`r69.4 / s92.2`) | 30/60, **FP=0/165** | **78.0% / 0.775** (`r77.6 / s78.2`) | 83.7% / 0.781 (`r58.1 / s93.9`) | 80.4% / 0.784 (`r70.9 / s85.7`) |
| **`M5` (3-Teacher Bal) @0.35** | 86.0% / 0.860 (`r83.7 / s88.2`) | 37/60, **FP=1/165** | 73.5% / 0.734 (`r83.9 / s66.5`) | 87.0% / 0.841 (`r76.7 / s91.1`) | 79.3% / 0.782 (`r81.4 / s78.1`) |
| **`M5` (3-Teacher Bal) @0.30** | **87.0% / 0.870** (`r87.8 / s86.3`) | **43/60**, **FP=2/165** | 71.5% / 0.715 (`r88.2 / s60.3`) | **87.7% / 0.855** (`r86.0 / s88.3`) | 78.4% / 0.778 (`r87.4 / s73.5`) |

---

## 4. Key Diagnostic Findings
1. **Clear Overall Winner: `M6_base_full_unbal` (Base Laya + Clean 3-Teacher 20k Unbalanced)**
   - #1 on Slice C All (`81.3%` acc, `0.792` F1, `0.8880` ROC-AUC, `0.8182` PR-AUC, `0.1349` Brier), #1 ROC-AUC on Slice C1 Written (`0.8610`), #1 ROC-AUC on Slice A `eval_100` (`0.9380`), and #1 Macro F1 (`0.817`) + Brier (`0.1054`) on Slice C2 YouTube.
   - Using cutoff **`p = 0.35`** lifts `M6`'s recall from `70.4% → 78.1%` on Slice C (`80.7%` written / `73.3%` YT) and `63.3% → 73.5%` on `eval_100` while keeping **zero (`0/165`) easy-negative FPs** on Slice B and `82.3%` overall Slice C specificity!
2. **Strong Recall-First Runner-Up: `M5_base_full_bal` (Base Laya + Clean 3-Teacher 20k Balanced)**
   - At `p = 0.30`, `M5` beats `M0` on **every single slice including Slice B (`43/60`, only `2/165` FP)**, hits **`87.7%` / `0.855` F1** on Slice C2 YouTube, and **`87.0%`** on `eval_100` — at a slight cost on written hard-negative precision (`60.3%` spec on C1 vs `M6`'s `74.9%` at `0.35`).
3. **Why Slice B `@0.50` was `30/60` on `M5`/`M6` despite `0.955` ROC-AUC:**
   - `M0` only got `42/60` on Slice B by blindly over-predicting `answers-it` (`47.8%` hard-negative rejection on Slice C — practically a coin flip on related-only fatwas!).
   - On Slice B, `M6`'s 99th-percentile easy-negative score is `0.175` (`max=0.228`), so at `p=0.15` `M6` separates **52/60 (`86.7%`)** positives with only `3/165` (`1.8%`) easy-neg FPs.
   - Inspecting `M6`'s lowest-`p` Slice B positives reveals the exact domain gap: Slice B questions were written in **short colloquial dialect** (`مات أبوي... أقدر أذبح عنه`, `أعمل في الدهان... طلاء جاف`) paired with **noisy first-500 ASR** (`خفقكم الله`, `لا فاس به`, `سيدة الشيخ`), whereas training questions were mostly Formal MSA (`ما حكم...`, `هل يجوز...`). Adding ~500–1,000 colloquial/dialect query paraphrases in a future v3 would close that remaining gap completely!
