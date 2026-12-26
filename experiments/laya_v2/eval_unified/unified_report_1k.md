# Daleel Laya v2 — Complete 1,000-Pair Slice C & OOD Al-Anazi Benchmark (`M0`–`M8`)

Date: 2026-12-08. Complete evaluation across ALL unseen benchmarks (`1,385` inferences per model, zero leakage):
- **Slice A (`eval_100`, `n=100`, 8 Qs):** Existing written gold (`49` pos / `13` hard neg / `38` unrelated).
- **Slice B (YouTube 55 Qs, `n=285`):** Exact `eval_youtube_judge.py` spec (`60` positives × 2 labels + `165` easy negatives).
- **Slice C — Complete 1,000-Pair LLM-Labeled Set, 122 pairs checked twice (`200` unseen Qs, `0` leakage, `sha256_16 = 07a85a605b92f9a3`):**
  - **C1 Written (`n=400`, 80 Qs):** `161` pos / `179` hard neg / `60` unrelated (100 each: Ibn Baz, Ibn Uthaymeen, Al-Lajnah, Saleh Al-Fawzan).
  - **C2 Fawzan YouTube (`n=300`, 60 Qs):** `86` pos / `118` hard neg / `96` unrelated (unseen non-test videos).
  - **C3 Aziz Farhan Al-Anazi YouTube (`n=300`, 60 Qs — 100% OOD unseen sheikh!):** `61` pos / `42` hard neg / `197` unrelated (**`200` Formal MSA + `100` Conversational Arabic**).

---

## 1. Master Leaderboard — Full 1,000-Pair Slice C & All Sub-Slices (`@ p = 0.50`)

| ID | Full Model Name | **Slice C 1,000** Acc / MF1 / AUC / PR-AUC | C1 Written (`400`) Acc / MF1 / AUC | C2 Fawzan YT (`300`) Acc / MF1 / AUC | **C3 Al-Anazi YT (`300`, OOD)** Acc / MF1 / Rec / Spec / AUC | Slice A `eval_100` Acc / AUC |
|---|---|---|---:|---:|---:|---:|
| **`M0`** | Production Baseline (Old GPT-4o Mini, 70% empty answers) | 68.0% / 0.673 / 0.831 / 0.677 | 61.5% / 0.613 / 0.756 | 75.3% / 0.731 / 0.846 | 69.3% / 0.661 / 95.1% / 62.8% / 0.931 | 75.0% / 0.872 |
| **`M1`** | Continual FT from M0 + DeepSeek 10k (Balanced) | 83.6% / 0.799 / 0.887 / 0.783 | 77.8% / 0.764 / 0.815 | 83.0% / 0.772 / 0.904 | 92.0% / 0.873 / 77.0% / 95.8% / 0.965 | 76.0% / 0.904 |
| **`M2`** | Continual FT from M0 + DeepSeek 10k (Unbalanced) | 83.6% / 0.789 / 0.898 / 0.801 | 75.5% / 0.733 / 0.812 | 83.7% / 0.763 / **0.926** | 94.3% / 0.906 / 77.0% / 98.7% / 0.984 | 75.0% / 0.930 |
| **`M3`** | Base Laya + DeepSeek 10k (Balanced) | 85.3% / 0.814 / 0.908 / 0.840 | 76.0% / 0.737 / 0.841 | **86.3%** / 0.814 / 0.918 | **96.7%** / **0.947** / 86.9% / 99.2% / 0.986 | 79.0% / 0.916 |
| **`M4`** | Base Laya + DeepSeek 10k (Unbalanced) | 84.9% / 0.813 / 0.914 / 0.840 | 76.8% / 0.755 / 0.845 | 84.0% / 0.779 / 0.916 | **96.7%** / 0.945 / 83.6% / **100%** / **0.989** | 75.0% / 0.930 |
| **`M5`** | **Base Laya + Clean 3-Teacher 20k: GPT+MM+DS (Balanced)** | 84.6% / 0.818 / 0.909 / 0.828 | **78.0%** / **0.775** / 0.843 | 83.7% / 0.781 / 0.922 | 94.3% / 0.912 / 85.2% / 96.7% / 0.981 | **81.0%** / 0.928 |
| **`M6`** | **Base Laya + Clean 3-Teacher 20k: GPT+MM+DS (Unbalanced)** | **85.6%** / **0.828** / **0.919** / **0.847** | 77.8% / 0.769 / **0.861** | 86.0% / **0.817** / 0.925 | 95.7% / 0.930 / 83.6% / 98.7% / 0.982 | 79.0% / **0.938** |
| **`M7`** | Base Laya + MiniMax-M3.1 7k Written-Only (Balanced) | 59.3% / 0.593 / 0.811 / 0.683 | 65.0% / 0.648 / 0.791 | 67.0% / 0.665 / 0.841 | 44.0% / 0.439 / **98.4%** / 30.1% / 0.895 | 76.0% / 0.866 |
| **`M8`** | Base Laya + MiniMax-M3.1 7k Written-Only (Unbalanced) | 79.0% / 0.768 / 0.876 / 0.766 | 72.2% / 0.719 / 0.814 | 81.3% / 0.778 / 0.892 | 85.7% / 0.811 / 90.2% / 84.5% / 0.947 | 70.0% / 0.893 |

---

## 2. OOD Unseen Sheikh (`C3` Al-Anazi): Formal MSA (`200`) vs Conversational Arabic (`100`) `@ p = 0.50`

| ID | Full Model Name | `C3` MSA (`200`) Acc / MF1 / `TP/TN/FP/FN` / AUC | `C3` Conversational (`100`) Acc / MF1 / `TP/TN/FP/FN` / AUC | `C3` Hard `related-only` (`42`) |
|---|---|---|---|---:|
| **`M0`** | Production Baseline (Old GPT-4o Mini) | 79.0% / 0.748 / `38/120/39/3` / 0.952 | **50.0%** / 0.495 / `20/30/50/0` / 0.918 | 16/42 (38.1%) |
| **`M1`** | Continual FT M0 + DeepSeek 10k (Bal) | 93.0% / 0.879 / `28/158/1/13` / 0.978 | 90.0% / 0.863 / `19/71/9/1` / 0.981 | 39/42 (92.9%) |
| **`M2`** | Continual FT M0 + DeepSeek 10k (Unbal) | 93.5% / 0.886 / `28/159/0/13` / 0.988 | 96.0% / 0.940 / `19/77/3/1` / 0.996 | 41/42 (97.6%) |
| **`M3`** | Base Laya + DeepSeek 10k (Balanced) | **96.0%** / **0.934** / `33/159/0/8` / 0.987 | 98.0% / 0.970 / `20/78/2/0` / **1.000** | **42/42 (100%)** |
| **`M4`** | Base Laya + DeepSeek 10k (Unbalanced) | 95.0% / 0.915 / `31/159/0/10` / **0.989** | **100.0%** / **1.000** / `20/80/0/0` / **1.000** | **42/42 (100%)** |
| **`M5`** | **Base Laya + Clean 3-Teacher 20k (Bal)** | 95.0% / 0.917 / `32/158/1/9` / 0.986 | 93.0% / 0.903 / `20/73/7/0` / **1.000** | 39/42 (92.9%) |
| **`M6`** | **Base Laya + Clean 3-Teacher 20k (Unbal)** | 95.5% / 0.925 / `32/159/0/9` / 0.982 | 96.0% / 0.940 / `19/77/3/1` / 0.994 | **42/42 (100%)** |
| **`M7`** | Base Laya + MiniMax-M3.1 7k (Bal) | 51.0% / 0.504 / `40/62/97/1` / 0.893 | 30.0% / 0.293 / `20/10/70/0` / 0.934 | 11/42 (26.2%) |
| **`M8`** | Base Laya + MiniMax-M3.1 7k (Unbal) | 92.0% / 0.881 / `35/149/10/6` / 0.958 | 73.0% / 0.697 / `20/53/27/0` / 0.982 | 30/42 (71.4%) |

---

## 3. Recommended Production Model & Operating Point

**Winner: `M6_base_full_unbal` (Base Laya + Clean 3-Teacher 20k: GPT + MiniMax + DeepSeek, Unbalanced)**
- **#1 overall on the complete 1,000-pair Slice C** on **Accuracy (`85.6%`)**, **Macro F1 (`0.828`)**, **ROC-AUC (`0.9191`)**, and **PR-AUC (`0.8468`)** — beating old `M0` by **`+17.6` accuracy points** and **`+0.155` Macro F1**, and beating every single-teacher model (`M1`–`M4`, `M7`–`M8`)!
- **Recommended operating threshold (`p = 0.30` or `p = 0.35`)** vs default `@0.50`:
  - **`M6 @ 0.50`** (strictest precision): `85.6%` Slice C 1k (`0.828` F1, `73.0%` rec / `91.2%` spec), `95.7%` Al-Anazi OOD (`42/42` hard neg rejected!), `79.0%` `eval_100`.
  - **`M6 @ 0.30`** (best recall/specificity balance for Daleel search!): **`84.9%` Slice C 1k (`0.830` F1 — highest across all models & thresholds!, `83.4%` pos recall / `85.5%` neg spec)**, **`95.7%` Al-Anazi OOD (`91.8%` rec / `96.7%` spec)**, **`86.3%` Fawzan YouTube C2**, **`82.0%` `eval_100`**, and **`0/165` easy-negative FPs** on Slice B!
