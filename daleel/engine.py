"""The search itself, without any page code:

    engine = SearchEngine.load(Settings(data_dir=Path("data")))
    result = engine.search("ما حكم التأمين على السيارات؟")
    for fatwa in result.shown.itertuples():
        print(fatwa.source, fatwa.title, result.judgements[fatwa.fatwa_id].verdict)

A question goes through: rewrite (optional) -> retrieve -> rerank -> judge -> consensus and summary (optional).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import time
import traceback
from typing import Any, NamedTuple

import pandas as pd

from . import config
from .config import SEARCH_MODE_PER_SCHOLAR, Settings
from .corpus import Corpus, load_corpus
from .llm import PROVIDER_LAYA
from .retrieval import Reranker, Retriever, numbered
from .schemas import VERDICTS, ConsensusVerdict, FatwaJudgement, QueryRewrite, Stat
from .stages.consensus import can_compare, classify_consensus
from .stages.judge import judge_candidates
from .stages.rewrite import rewrite_query
from .stages.summary import summarize_opinions


class ModelChoice(NamedTuple):
    provider: str
    model: str


@dataclass
class SearchOptions:
    """The defaults run fully locally. A stage set to None is skipped."""
    mode: str = SEARCH_MODE_PER_SCHOLAR
    scholars: list[str] | None = None  # None or empty: all
    per_scholar: int = config.DEFAULT_X_PER_SCHOLAR  # results for each scholar (per-scholar mode)
    show_n: int = config.DEFAULT_SHOW_N  # results in total (overall mode)
    retrieve_k: int = config.DEFAULT_RETRIEVE_K
    rerank_pool: int = config.DEFAULT_RERANK_POOL
    min_rerank_score: float | None = None

    judge: ModelChoice | None = ModelChoice(PROVIDER_LAYA, config.DEFAULT_LAYA_MODEL)
    laya_threshold: float = config.DEFAULT_LAYA_THRESHOLD
    max_candidate_chars: int = config.DEFAULT_MAX_CANDIDATE_CHARS
    show_verdicts: list[str] = field(default_factory=lambda: list(VERDICTS))

    rewrite: ModelChoice | None = None
    consensus: ModelChoice | None = None
    summary: ModelChoice | None = None


@dataclass
class SearchResult:
    query: str
    search_query: str  # what was searched: the rewritten question, or the question itself
    rewrite: QueryRewrite | None = None
    retrieved: pd.DataFrame = field(default_factory=pd.DataFrame)  # every candidate, by embedding score
    ranked: pd.DataFrame = field(default_factory=pd.DataFrame)  # the best ones after reranking
    shown: pd.DataFrame = field(default_factory=pd.DataFrame)  # `ranked` without the verdicts the user hides
    judgements: dict[int, FatwaJudgement] = field(default_factory=dict)  # by fatwa_id
    consensus: ConsensusVerdict | None = None
    summary: str | None = None
    steps: list[Stat] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)  # a failed optional stage is reported here, not raised
    failure: str | None = None  # set when the search itself failed, so there are no results


class SearchEngine:
    def __init__(self, retriever: Retriever, reranker: Reranker, judge_device: str = "cpu"):
        self.retriever, self.reranker, self.judge_device = retriever, reranker, judge_device

    @classmethod
    def load(cls, settings: Settings) -> SearchEngine:
        """Load the corpus and the models. The Laya judge is loaded at its first use."""
        print(f"Data dir: {settings.data_dir}")
        corpus = load_corpus(settings.data_dir)
        print(f"Loaded {len(corpus.df):,} fatwas · Scholars: {corpus.scholars}")
        engine = cls(
            Retriever.load(corpus, settings.device_embedder), Reranker.load(settings.device_reranker), settings.device_judge
        )
        print("Models loaded.")
        if settings.warmup:
            engine.warmup()
        return engine

    @property
    def corpus(self) -> Corpus:
        return self.retriever.corpus

    @property
    def scholars(self) -> list[str]:
        return self.corpus.scholars

    def warmup(self) -> None:
        try:
            t0 = time.perf_counter()
            question = "ما هي كفارة اليمين؟"
            self.reranker.rerank(question, self.retriever.search(question, config.DEFAULT_SHOW_N))
            print(f"Warmup done in {time.perf_counter() - t0:.2f}s")
        except Exception as e:
            print(f"Warmup skipped: {type(e).__name__}: {e}")

    def search(
        self, query: str, options: SearchOptions | None = None, progress: Callable[[str], None] = lambda stage: None
    ) -> SearchResult:
        """`progress` is called with the name of each stage as it starts, then with "done"."""
        o = options or SearchOptions()
        query = (query or "").strip()
        r = SearchResult(query=query, search_query=query)
        if not query:
            return r
        started = time.perf_counter()

        progress("rewrite")
        if o.rewrite:
            r.rewrite = self._stage(r, "Query rewrite", o.rewrite, lambda: (*rewrite_query(*o.rewrite, query), ""))
            if r.rewrite:
                r.search_query = r.rewrite.improved_query.strip() or query
        else:
            r.steps.append(Stat("Query rewrite", note="disabled"))

        try:
            self._find(r, o, progress)
        except Exception as e:
            r.steps.append(Stat("Total", sum(s.seconds for s in r.steps), note="aborted"))
            return SearchResult(
                query=query, search_query=query, steps=r.steps, errors=[*r.errors, f"Retrieval/Rerank failed: {e}"],
                failure=traceback.format_exc().strip().splitlines()[-1],
            )

        self._judge(r, o, progress)
        self._compare(r, o, progress)
        r.steps.append(Stat("Total", time.perf_counter() - started))
        progress("done")
        return r

    # --- Stages ---

    def _stage(self, r: SearchResult, label: str, choice: ModelChoice, work: Callable[[], tuple[Any, dict, str]]) -> Any:
        """Run and time an optional stage: `work` returns (value, usage, note). If it fails, the search goes on
        without it and the user is told."""
        t0 = time.perf_counter()
        try:
            value, usage, note = work()
        except Exception as e:
            r.errors.append(f"{label} failed ({choice.provider} / {choice.model}): {type(e).__name__}: {e}")
            r.steps.append(Stat(label, time.perf_counter() - t0, provider=choice.provider, model=choice.model, note="failed"))
            return None
        r.steps.append(Stat(label, time.perf_counter() - t0, **usage, provider=choice.provider, model=choice.model, note=note))
        return value

    def _find(self, r: SearchResult, o: SearchOptions, progress: Callable[[str], None]) -> None:
        """Retrieve and rerank: fills r.retrieved and r.ranked."""
        scholars = o.scholars or self.scholars
        progress("retrieve")
        t0 = time.perf_counter()
        if o.mode == SEARCH_MODE_PER_SCHOLAR:
            pool = max(int(o.per_scholar), min(int(o.rerank_pool), 20))
            found = [self.retriever.search(r.search_query, pool, [s]) for s in scholars]
            found = [f for f in found if len(f)]
            r.retrieved = pd.concat(found, ignore_index=True) if found else pd.DataFrame()
            r.steps.append(Stat("Embedding retrieval", time.perf_counter() - t0,
                                note=f"{len(r.retrieved)} candidates across {len(scholars)} scholars"))
            progress("rerank")
            t0 = time.perf_counter()
            best = [self.reranker.rerank(r.search_query, f, o.min_rerank_score).head(int(o.per_scholar)) for f in found]
            if best:
                # Keep each scholar's quota, but order the combined list by
                # rerank score so "best match" really is the best match.
                r.ranked = numbered(pd.concat(best, ignore_index=True).sort_values("reranker_score", ascending=False, kind="stable"))
            note = f"{len(r.ranked)} selected ({o.per_scholar}/scholar)"
        else:
            r.retrieved = self.retriever.search(r.search_query, o.retrieve_k, scholars)
            r.steps.append(Stat("Embedding retrieval", time.perf_counter() - t0, note=f"{len(r.retrieved)} candidates"))
            progress("rerank")
            t0 = time.perf_counter()
            pool = min(int(o.rerank_pool), len(r.retrieved))
            ranked = self.reranker.rerank(r.search_query, r.retrieved.head(pool), o.min_rerank_score)
            r.ranked = ranked.head(max(1, int(o.show_n))).copy()
            note = f"over {pool}"
        r.steps.append(Stat("Mizan v3 Turbo rerank", time.perf_counter() - t0, note=note))

    def _judge(self, r: SearchResult, o: SearchOptions, progress: Callable[[str], None]) -> None:
        """Fills r.judgements, and r.shown: the ranked fatwas without the verdicts the user hides."""
        r.shown = r.ranked
        if not o.judge or not len(r.ranked):
            r.steps.append(Stat("Judge", note="no candidates" if o.judge else "disabled"))
            return
        progress("judge")
        cutoff = f" (p≥{o.laya_threshold:.2f})" if o.judge.provider == PROVIDER_LAYA else ""

        def work():
            judgements, usage = judge_candidates(
                *o.judge, r.query, r.ranked, int(o.max_candidate_chars), o.laya_threshold, self.judge_device
            )
            return judgements, usage, f"{len(judgements)} judged{cutoff}"

        r.judgements = self._stage(r, "Judge", o.judge, work) or {}
        unrated = [j for j in r.judgements.values() if j.verdict == "unknown"]
        if unrated:
            r.errors.append(f"The judge could not rate {len(unrated)} of {len(r.judgements)} results: {unrated[0].explanation}")
        if r.judgements and o.show_verdicts:
            allowed = {*o.show_verdicts, "unknown"}  # a fatwa the judge could not rate is shown, not lost
            keep = [r.judgements[int(f)].verdict in allowed if int(f) in r.judgements else True for f in r.ranked["fatwa_id"]]
            r.shown = r.ranked[keep].reset_index(drop=True)

    def _compare(self, r: SearchResult, o: SearchOptions, progress: Callable[[str], None]) -> None:
        """Consensus and summary compare answers to the question. A fatwa judged off-topic would look like a different
        opinion, so it is left out; one the judge could not rate stays in."""
        fatwas = r.ranked
        if r.judgements:
            off_topic = [f for f, j in r.judgements.items() if j.verdict == "does-not-answer"]
            fatwas = fatwas[~fatwas["fatwa_id"].isin(off_topic)].reset_index(drop=True)

        if o.consensus and can_compare(fatwas):
            progress("consensus")

            def work():
                verdict, usage = classify_consensus(*o.consensus, r.query, fatwas)
                return verdict, usage, verdict.consensus

            r.consensus = self._stage(r, "Consensus classification", o.consensus, work)
        else:
            r.steps.append(Stat("Consensus classification", note="needs two scholars" if o.consensus else "disabled"))

        if o.summary and len(fatwas):
            progress("summary")

            def work():
                text, usage = summarize_opinions(*o.summary, r.query, fatwas)
                return text, usage, f"{len(text)} chars"

            r.summary = self._stage(r, "Comparative summary", o.summary, work)
        else:
            r.steps.append(Stat("Comparative summary", note="no candidates" if o.summary else "disabled"))
