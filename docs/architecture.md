# Architecture

How the multi-scholar fatwa search and AI consensus works, and why it is built this way.

## 1. Overview

A query passes through up to six stages. Retrieval, reranking and the default relevance judge (a fine-tuned Laya model) run locally and need no API keys. The LLM stages (query rewrite, consensus classification and comparative summary) are modular and optional.

```mermaid
flowchart TD
    Q[User question<br/>any language] --> RW{{Rewrite / translate<br/>Gemini / OpenRouter, optional}}
    RW --> M{Search Mode}
    M -->|Mode 1: X per scholar| S1[Retrieve top-K candidates per scholar<br/>Qwen3-Embedding-0.6B]
    M -->|Mode 2: Top X overall| S2[Retrieve top-K candidates across all selected scholars<br/>Qwen3-Embedding-0.6B]
    S1 --> R1[Rerank candidates per scholar<br/>Mizan-Rerank-v3-Turbo]
    S2 --> R2[Rerank global pool<br/>Mizan-Rerank-v3-Turbo]
    R1 --> J{{Judge each result<br/>Fine-tuned Laya, local default; Gemini / OpenRouter optional}}
    R2 --> J
    J --> CS{{Consensus Classification<br/>Gemini or JEV, optional}}
    J --> SM{{Comparative Summary<br/>Gemini only, optional}}
    CS --> O[Cards with Scholar Badges + Consensus Panel]
    SM --> O
```

| Stage | What it does | Default model |
| --- | --- | --- |
| **Rewrite (optional)** | Converts any language or colloquial dialect into a canonical Arabic search query. | `gemini-2.5-flash` |
| **Retrieve (Mode 1)** | Encodes the query and takes the top cosine candidates independently for each selected scholar. | `Qwen/Qwen3-Embedding-0.6B` |
| **Retrieve (Mode 2)** | Encodes the query and takes the top cosine candidates across the unified multi-scholar pool. | `Qwen/Qwen3-Embedding-0.6B` |
| **Rerank** | Cross-encoder rescores each (query, fatwa) pair and orders candidate fatwas. | `ALJIACHI/Mizan-Rerank-v3-Turbo` |
| **Judge** | Labels each shown result `answers-it` or `does-not-answer`. | Fine-tuned Laya (`ZenoAbderrahim/laya-multilingual-fatwa-relevance`), local; Gemini, OpenRouter or JEV as alternatives |
| **Consensus (optional)** | Classifies whether retrieved scholars agree (`agree`), partially agree (`partially-agree`), or diverge (`disagree`). | Gemini or JEV |
| **Summary (optional)** | Synthesizes an objective Arabic summary comparing the scholars' positions with attribution. | Gemini |

### Code map

`daleel.engine` is the search; `daleel.web` is the page. The engine never imports the page, so it can be used alone. `tests/test_structure.py` checks this.

| File | What it does |
| --- | --- |
| `daleel/engine.py` | `SearchEngine.search(question, options)`: runs the stages in order and returns a `SearchResult` |
| `daleel/corpus.py` | Downloads and loads the fatwas and embeddings, adds extra (YouTube) datasets |
| `daleel/retrieval.py` | Embedding search and reranking |
| `daleel/stages/` | One file per AI step: `judge.py`, `rewrite.py`, `consensus.py`, `summary.py`. None depends on another |
| `daleel/llm.py` | Calls to Gemini and OpenRouter, and the model lists |
| `daleel/schemas.py` | The data passed between stages, and how a model's verdict is read |
| `daleel/feedback.py` | Saves votes as training examples |
| `daleel/config.py` | Models, limits, folders, API keys |
| `daleel/web/` | `page.py` (controls), `render.py` (HTML), `i18n.py` (texts), `static/` (CSS and JavaScript) |

**Use the search in another program** (`pip install git+https://github.com/AbderrahimZineddineEsi/daleel.git`):

```python
from pathlib import Path
from daleel.config import Settings
from daleel.corpus import download_corpus
from daleel.engine import SearchEngine, SearchOptions

data = Path("data")
download_corpus(data)
engine = SearchEngine.load(Settings(data_dir=data))
result = engine.search("ما حكم التأمين على السيارات؟", SearchOptions(per_scholar=1))
for fatwa in result.shown.itertuples():
    print(fatwa.source, fatwa.title, result.judgements[fatwa.fatwa_id].verdict)
```

**Turn a step off:** set it to `None` in `SearchOptions` (for example `judge=None`).

**Remove a step for good,** for example the summary: delete `stages/summary.py`, its block in `SearchEngine._compare()`, and its controls in `web/page.py` (`_settings_sidebar`, `_search_inputs`, `_options`, `_connect_settings`).

**Add a step:** write `stages/<name>.py` with a function that returns `(value, usage)`, add an option and a result field in `engine.py`, and call it through `self._stage(...)`, which times it and reports a failure without stopping the search.

---

## 2. Multi-Scholar Corpus

The cleaned corpus holds **40,062 fatwas** from seven sources. The app indexes the **four largest (39,646 fatwas)**. The three smallest sources are kept in the dataset but excluded from search, because a few hundred fatwas or fewer is too little coverage to answer most questions (see `INCLUDED_SCHOLARS` in `daleel/config.py`):

| Scholar / Source | Fatwas | Origin / Provenance | Indexed |
| --- | --- | --- | :---: |
| **Sheikh Abdulaziz ibn Baz** | 19,727 | Official portal `binbaz.org.sa` | yes |
| **Sheikh Muhammad ibn Saalih al-Uthaymeen** | 9,119 | Official fatwas archive `ibnothaymeen.com` | yes |
| **Al-Lajnah Ad-Da'imah lil-Ifta / Council of Senior Scholars** | 9,086 | General Presidency of Scholarly Research and Ifta (`alifta.gov.sa`) | yes |
| **Sheikh Saleh Al-Fawzan** | 1,714 | Official lessons & rulings archive | yes |
| **Sheikh Abdullah al-Manee'** | 233 | Council of Senior Scholars (`alifta.gov.sa`) | excluded |
| **Sheikh Abdulaziz Aal ash-Sheikh** | 135 | Grand Mufti corner (`alifta.gov.sa`) | excluded |
| **Sheikh Saleh bin Humaid** | 48 | Council of Senior Scholars (`alifta.gov.sa`) | excluded |
| **Total** | **40,062** | Unified master index (`multi_scholar_clean.csv`) | 39,646 |

### Preprocessing & Corrections:
- **Uthaymeen Title Extraction:** Resolved a major scraping flaw in raw corpora where ~90% of fatwa titles were generic hierarchy breadcrumbs (e.g. `الطهارة >> المياه`), while the specific question/ruling title was stored in category metadata. The cleaning pipeline extracts the specific title to anchor semantic embeddings.
- **Al-Lajnah Ad-Da'imah Hierarchy Cleanup:** Stripped administrative navigation prefixes (`تصفح برقم المجلد >> ...`) into clean topic titles while keeping volume numbers in metadata.
- **Corrupted Record Pruning:** Discarded entries without answer bodies or with unresolvable scraping failures.
- **Normalization:** Light-touch NFKC normalization, `ftfy` mojibake repair, and HTML entity stripping without altering Arabic orthography or diacritics.

---

## 3. Search Modes

Users can toggle between two retrieval modes based on search intent:

1. **Mode 1: X Answers per Scholar (`per_scholar`)**:
   - Searches and reranks each scholar's sub-index separately.
   - Guarantees exactly X answers for each selected scholar (e.g. 2 fatwas from Ibn Baz, 2 from Ibn Uthaymeen, 2 from Al-Lajnah Ad-Da'imah).
   - Prevents a single prolific scholar from dominating the result list and enables direct, balanced side-by-side comparison.
2. **Mode 2: Top X Answers Overall (`overall`)**:
   - Considers all fatwas from all selected scholars as one unified pool.
   - Sorts candidates purely by reranker score, finding the single best answers regardless of which scholar issued them.

---

## 4. AI Consensus & Comparative Synthesis

When multiple scholars' fatwas are retrieved, users frequently want to know: *Do they agree on this issue, and what are their respective stances?*

When the judge is on, fatwas it labels `does-not-answer` are left out of both stages: an off-topic fatwa would look like a different opinion. They still appear in the results. A fatwa the judge could not rate stays in. Consensus also needs fatwas by at least two different scholars; `Saleh Al-Fawzan` and `Saleh Al-Fawzan (YouTube)` count as one.

1. **Consensus Classification:**
   - **`agree`:** All scholars agree on the core ruling.
   - **`partially-agree`:** General agreement on the fundamental ruling with differences in conditions, details, or exceptions.
   - **`disagree`:** Substantive disagreement (e.g. permissible vs prohibited, obligatory vs recommended).
   - Supported via **Gemini** (structured JSON schema) or **JEV** (`typesafe/jev-*` via OpenRouter Decisions API).
2. **Comparative Summary (Gemini):**
   - Synthesizes an objective, coherent Arabic summary stating what each scholar concluded, highlighting points of consensus and points of nuance.

---

## 5. Hardware & Scalability

- **Unified In-Memory Index:** At ~40K × 1,024 floats, the normalized float32 embedding matrix is about 160 MB. A single matrix multiply over it takes milliseconds, so an external vector database would add complexity without a speed benefit at this scale.
- **Reranker Memory Footprint:** `ALJIACHI/Mizan-Rerank-v3-Turbo` (149M-parameter ModernBERT) runs in fp16 on GPUs with fast half precision (compute capability 7.0+, e.g. T4). Older cards such as the GTX 1050 run fp16 several times slower than fp32, so there it stays in fp32 (~0.6 GB of weights) with a batch size of 4 (~1 GB peak), which still fits next to the Laya judge on a 3 GB card.
- **Graceful Asset Fallback:** The application seamlessly falls back to the Bin Baz base corpus if the new multi-scholar `.pt` embeddings have not yet been downloaded, ensuring zero-downtime development and testing.
