"""The Gradio page. build_ui() creates each part, then connects them; no search logic lives here.

The components are attributes of one namespace `c` (c.query, c.judge_model...), so a control can be added or removed in
its own section and in _search_inputs().
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any

import gradio as gr
import torch

from ..config import (
    DEFAULT_LAYA_MODEL, DEFAULT_LAYA_THRESHOLD, DEFAULT_MAX_CANDIDATE_CHARS, DEFAULT_RERANK_POOL, DEFAULT_RETRIEVE_K,
    DEFAULT_SHOW_N, DEFAULT_X_PER_SCHOLAR, EMBEDDER_MODEL_NAME, GEMINI_API_KEY_ENV, MAX_RETRIEVE_K,
    OPENROUTER_API_KEY_ENV, RERANKER_MODEL_NAME, SEARCH_MODE_OVERALL, SEARCH_MODE_PER_SCHOLAR, Settings, use_request_keys,
)
from ..engine import ModelChoice, SearchEngine, SearchOptions, SearchResult
from ..feedback import record_user_feedback
from ..llm import JUDGE_PROVIDERS, PROVIDER_GEMINI, PROVIDER_LAYA, PROVIDERS, default_model_for, models_for
from ..schemas import VERDICTS
from .i18n import I18N, PROGRESS, SEARCH_MODES, SEARCH_MODES_EN
from .render import (
    EMPTY_PIPELINE, EMPTY_TABLE, STATIC, dataframe_for_display, df_to_html, error_modal_html, esc, render_brand_html,
    render_consensus_box, render_empty_results, render_loading_results, render_modal_html, render_pipeline,
    render_query_panel, render_results_cards, render_sidebar_header,
)

CSS = (STATIC / "style.css").read_text(encoding="utf-8")
PAGE_JS = (STATIC / "page.js").read_text(encoding="utf-8")
HIDE_VOTES_CSS = ".fq-card-votes { display: none !important; }"
TOGGLE_THEME_JS = (STATIC / "toggle_theme.js").read_text(encoding="utf-8")


def page_css(settings: Settings) -> str:
    return CSS + HIDE_VOTES_CSS if settings.public_demo else CSS


def build_ui(engine: SearchEngine, settings: Settings) -> gr.Blocks:
    c = SimpleNamespace()
    with gr.Blocks(title="Fatwa Search — Multi-Scholar RAG") as demo:
        gr.HTML(f"<style>{page_css(settings)}</style>", visible=False)
        c.sidebar_open = gr.State(False)
        c.lang = gr.State("ar")
        _top_bar(c, engine)
        _search_box(c, engine)
        _result_tabs(c)
        _settings_sidebar(c, engine, settings)
        c.search_state = gr.State({})  # the last results, so that a vote can be saved with its question

        _connect_search(c, engine)
        _connect_feedback(c, settings)
        c.theme_btn.click(fn=None, inputs=[], outputs=[], js=TOGGLE_THEME_JS)
        _connect_language(c, engine)
        _connect_settings(c)
        # On load, because browsers do not run a <script> that is added to the page as HTML
        demo.load(fn=None, js=f"() => {{ {PAGE_JS} }}")
    return demo


# --- Parts of the page ---


def _top_bar(c: SimpleNamespace, engine: SearchEngine) -> None:
    with gr.Row(elem_id="fq-top"):
        c.brand_html = gr.HTML(render_brand_html("ar", len(engine.corpus.df), len(engine.scholars)), elem_classes="fq-flat")
        c.lang_btn = gr.Button("English", elem_id="fq-lang-btn", size="sm", scale=0)
        c.theme_btn = gr.Button("Light", elem_id="fq-theme-btn", size="sm", scale=0)
        c.settings_btn = gr.Button(I18N["ar"]["settings_btn"], elem_id="fq-settings-btn", size="sm", scale=0)


def _search_box(c: SimpleNamespace, engine: SearchEngine) -> None:
    available_scholars = engine.scholars
    with gr.Group(elem_id="fq-search-wrap"):
        c.query = gr.Textbox(
            placeholder=I18N["ar"]["placeholder"],
            show_label=False,
            container=False,
            lines=1,
            max_lines=5,
            rtl=True,
            autofocus=True,
            submit_btn=True,
            elem_id="fq-query",
        )
    with gr.Row(elem_id="fq-controls", equal_height=False):
        c.search_mode = gr.Radio(
            choices=SEARCH_MODES,
            value=SEARCH_MODE_PER_SCHOLAR,
            label=I18N["ar"]["search_mode_label"],
            scale=0,
            min_width=260,
            elem_id="fq-mode",
        )
        c.selected_scholars = gr.CheckboxGroup(
            choices=available_scholars,
            value=available_scholars,
            label=I18N["ar"]["scholars_label"],
            scale=1,
            elem_id="fq-scholars",
        )
        c.x_per_scholar = gr.Slider(
            1, 5, value=DEFAULT_X_PER_SCHOLAR, step=1,
            label=I18N["ar"]["x_per_scholar_label"],
            visible=True, scale=0, min_width=190, elem_classes="fq-count",
        )
        c.show_n = gr.Slider(
            1, 20, value=DEFAULT_SHOW_N, step=1,
            label=I18N["ar"]["show_n_label"],
            visible=False, scale=0, min_width=190, elem_classes="fq-count",
        )
    c.query_info = gr.HTML(I18N["ar"]["empty_query"], elem_classes="fq-flat")


def _result_tabs(c: SimpleNamespace) -> None:
    with gr.Tabs(elem_id="fq-tabs"):
        with gr.Tab("Results"):
            c.results_html = gr.HTML(render_empty_results("ar"), elem_classes="fq-flat")

            # Hidden feedback trigger and payload for modal dialog submission
            c.fb_payload = gr.Textbox(value="", elem_id="fq-fb-payload", elem_classes=["fq-hidden"])
            c.fb_trigger = gr.Button("Submit Feedback", elem_id="fq-fb-trigger", elem_classes=["fq-hidden"])
            gr.HTML(render_modal_html())

        with gr.Tab("Pipeline"):
            c.stats_html = gr.HTML(EMPTY_PIPELINE, elem_classes="fq-flat")
        with gr.Tab("Debug"):
            gr.HTML(
                "<div class='fq-sect-title'>Reranked candidates</div>"
                "<div class='fq-sect-sub'>The fatwas that were shown/judged.</div>",
                elem_classes="fq-flat",
            )
            c.rerank_html = gr.HTML(EMPTY_TABLE, elem_classes="fq-flat")
            gr.HTML(
                "<div class='fq-sect-title'>Embedding retrieval</div>"
                "<div class='fq-sect-sub'>Raw top-K by cosine similarity, before reranking.</div>",
                elem_classes="fq-flat",
            )
            c.retrieval_html = gr.HTML(EMPTY_TABLE, elem_classes="fq-flat")
            gr.HTML("<div class='fq-sect-title'>Error log</div>", elem_classes="fq-flat")
            c.error_text = gr.Textbox(
                show_label=False, lines=8, max_lines=20, interactive=False, rtl=False,
                buttons=["copy"], placeholder="No errors.", elem_id="fq-errlog",
            )


def _settings_sidebar(c: SimpleNamespace, engine: SearchEngine, settings: Settings) -> None:
    """(1) the local judge, the only AI step on by default; (2) optional LLM features, each showing its provider and
    model only when enabled; (3) retrieval; (4) system info."""
    with gr.Sidebar(label="Settings", open=False, position="right", width=420) as c.sidebar:
        c.sidebar_header = gr.HTML(render_sidebar_header("ar"), elem_classes="fq-flat")
        with gr.Accordion("1 · Relevance judge", open=True):
            gr.Markdown(
                "Checks whether each result **directly answers** your question. "
                "The default is the fine-tuned Laya model, which runs locally: free, no API key."
            )
            c.judge_enabled = gr.Checkbox(value=True, label="Judge each result")
            with gr.Group() as c.judge_opts:
                c.judge_provider = gr.Radio(
                    [PROVIDER_LAYA] if settings.public_demo else JUDGE_PROVIDERS, value=PROVIDER_LAYA, label="Judge"
                )
                c.judge_model = gr.Dropdown(
                    models_for(PROVIDER_LAYA), value=default_model_for(PROVIDER_LAYA),
                    label="Model", allow_custom_value=True, filterable=True,
                )
                c.laya_threshold = gr.Slider(
                    0.10, 0.90, value=DEFAULT_LAYA_THRESHOLD, step=0.05,
                    label="Laya cutoff P(answers-it)",
                    info="0.30 recommended for balanced recall (v2 M6); 0.50 for strict precision.",
                    visible=True,
                )
            c.filter_verdicts = gr.CheckboxGroup(
                choices=[(I18N["ar"]["verdict_answers"], "answers-it"), (I18N["ar"]["verdict_does_not_answer"], "does-not-answer")],
                value=list(VERDICTS),
                label="Show results judged as",
                info=I18N["ar"]["filter_info"],
            )

        with gr.Accordion("2 · Optional AI features (API key needed)", open=False, visible=not settings.public_demo):
            gr.Markdown(
                "All **off by default**. Each one calls a cloud LLM (Gemini or OpenRouter), "
                "so it needs an API key and adds a few seconds and a small cost per search."
            )
            c.rewrite_enabled = gr.Checkbox(
                value=False,
                label="Rewrite / translate the question",
                info="Turns any language or dialect into a clean Arabic search query.",
            )
            with gr.Group(visible=False) as c.rewrite_opts:
                c.rewrite_provider = gr.Radio(PROVIDERS, value=PROVIDER_GEMINI, label="Provider")
                c.rewrite_model = gr.Dropdown(
                    models_for(PROVIDER_GEMINI), value=default_model_for(PROVIDER_GEMINI),
                    label="Model", allow_custom_value=True, filterable=True,
                )
            c.consensus_enabled = gr.Checkbox(
                value=False,
                label="Scholar consensus",
                info="Labels whether the scholars agree, partially agree, or disagree.",
            )
            with gr.Group(visible=False) as c.consensus_opts:
                c.consensus_provider = gr.Radio(PROVIDERS, value=PROVIDER_GEMINI, label="Provider")
                c.consensus_model = gr.Dropdown(
                    models_for(PROVIDER_GEMINI), value=default_model_for(PROVIDER_GEMINI),
                    label="Model", allow_custom_value=True, filterable=True,
                )
            c.summary_enabled = gr.Checkbox(
                value=False,
                label="Comparative summary",
                info="Writes an Arabic summary comparing what each scholar said.",
            )
            with gr.Group(visible=False) as c.summary_opts:
                c.summary_provider = gr.Radio(PROVIDERS, value=PROVIDER_GEMINI, label="Provider")
                c.summary_model = gr.Dropdown(
                    models_for(PROVIDER_GEMINI), value=default_model_for(PROVIDER_GEMINI),
                    label="Model", allow_custom_value=True, filterable=True,
                )
            with gr.Accordion("API keys", open=False):
                gr.Markdown("Leave blank to use `GEMINI_API_KEY` / `OPENROUTER_API_KEY` from your `.env`.")
                c.gemini_key_input = gr.Textbox(
                    value="", type="password", label="Gemini API key", placeholder="AIza…",
                )
                c.openrouter_key_input = gr.Textbox(
                    value="", type="password", label="OpenRouter API key", placeholder="sk-or-v1-…",
                )

        with gr.Accordion("3 · Retrieval", open=False):
            c.retrieve_k = gr.Slider(5, MAX_RETRIEVE_K, value=DEFAULT_RETRIEVE_K, step=1,
                                   label="Candidates to retrieve", info="Top-K from the embedding search.")
            c.rerank_pool = gr.Slider(1, DEFAULT_RETRIEVE_K, value=DEFAULT_RERANK_POOL, step=1,
                                    label="Candidates to rerank", info="How many of those the cross-encoder rescores.")
            c.max_candidate_chars = gr.Slider(500, 8000, value=DEFAULT_MAX_CANDIDATE_CHARS, step=250,
                                            label="Judge text limit", info="Characters of each fatwa sent to the judge.")
            c.min_rerank_score = gr.Number(value=None, label="Minimum rerank score", info="Leave blank for no filter.")
        with gr.Accordion("4 · System", open=False):
            gr.HTML(_system_info(engine, settings), elem_classes="fq-flat")
        c.reset_btn = gr.Button(I18N["ar"]["reset_btn"], size="sm")


def _system_info(engine: SearchEngine, settings: Settings) -> str:
    gpu, vram = "None (CPU only)", "0 MB"
    if torch.cuda.is_available():
        try:
            gpu = torch.cuda.get_device_name(0)
            vram = f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
        except Exception:
            gpu = "CUDA Device"

    def key_chip(env: str, name: str) -> str:
        ok = bool(os.getenv(env))
        return f'<span class="fq-key {"ok" if ok else "no"}">{"✓" if ok else "✕"} {name}</span>'

    return (
        f"<div class='fq-keys'>{key_chip(GEMINI_API_KEY_ENV, 'Gemini key')}"
        f"{key_chip(OPENROUTER_API_KEY_ENV, 'OpenRouter key')}</div>"
        "<dl class='fq-sys' style='margin-top:12px'>"
        f"<dt>Detected GPU</dt><dd>{esc(gpu)} ({esc(vram)} VRAM)</dd>"
        f"<dt>Embedder</dt><dd>{esc(EMBEDDER_MODEL_NAME)} · <b>{esc(settings.device_embedder)}</b></dd>"
        f"<dt>Reranker</dt><dd><b>{esc(RERANKER_MODEL_NAME)}</b> · <b>{esc(settings.device_reranker)}</b></dd>"
        f"<dt>Judge</dt><dd>{esc(DEFAULT_LAYA_MODEL.split('/')[-1])} (p≥{DEFAULT_LAYA_THRESHOLD:.2f}) · <b>{esc(settings.device_judge)}</b></dd>"
        f"<dt>Corpus</dt><dd>{len(engine.corpus.df):,} fatwas · {len(engine.scholars)} scholars</dd></dl>"
    )


# --- Searching ---


def _search_inputs(c: SimpleNamespace) -> list[Any]:
    """In the order of _options()'s arguments."""
    return [
        c.search_mode, c.selected_scholars, c.x_per_scholar,
        c.rewrite_enabled, c.rewrite_provider, c.rewrite_model,
        c.judge_enabled, c.judge_provider, c.judge_model,
        c.consensus_enabled, c.consensus_provider, c.consensus_model,
        c.summary_enabled, c.summary_provider, c.summary_model,
        c.retrieve_k, c.rerank_pool, c.show_n,
        c.max_candidate_chars, c.min_rerank_score, c.filter_verdicts,
        c.gemini_key_input, c.openrouter_key_input,
        c.laya_threshold,
    ]


def _options(
    mode, scholars, per_scholar,
    rewrite_on, rewrite_provider, rewrite_model,
    judge_on, judge_provider, judge_model,
    consensus_on, consensus_provider, consensus_model,
    summary_on, summary_provider, summary_model,
    retrieve_k, rerank_pool, show_n,
    max_candidate_chars, min_rerank_score, show_verdicts,
    gemini_key, openrouter_key,
    laya_threshold,
) -> SearchOptions:
    use_request_keys(gemini_key or "", openrouter_key or "")
    return SearchOptions(
        mode=mode, scholars=scholars, per_scholar=per_scholar, show_n=show_n,
        retrieve_k=retrieve_k, rerank_pool=rerank_pool, min_rerank_score=min_rerank_score,
        judge=ModelChoice(judge_provider, judge_model) if judge_on else None,
        laya_threshold=DEFAULT_LAYA_THRESHOLD if laya_threshold is None else float(laya_threshold),
        max_candidate_chars=max_candidate_chars, show_verdicts=show_verdicts,
        rewrite=ModelChoice(rewrite_provider, rewrite_model) if rewrite_on else None,
        consensus=ModelChoice(consensus_provider, consensus_model) if consensus_on else None,
        summary=ModelChoice(summary_provider, summary_model) if summary_on else None,
    )


def render_result(r: SearchResult, judged: bool, lang: str) -> tuple[str, str, str, str, str, str]:
    """The question panel, timings, retrieval table, rerank table, result cards and error log."""
    judge_map = r.judgements if judged else None
    if r.failure:
        cards = f'<p class="empty">{I18N[lang]["empty_failed"]}</p>'
    else:
        cards = render_results_cards(
            r.shown, judge_map=judge_map, judge_enabled=judged,
            consensus_box_html=render_consensus_box(r.consensus, r.summary, lang=lang), lang=lang,
        )
    return (
        render_query_panel(r.query, r.search_query, r.rewrite, r.errors, r.judgements, judged, r.consensus, lang=lang),
        render_pipeline(r.steps, lang=lang),
        df_to_html(dataframe_for_display(r.retrieved)),
        df_to_html(dataframe_for_display(r.ranked, judge_map=judge_map)),
        cards,
        "\n\n".join([*r.errors, *([r.failure] if r.failure else [])]),
    )


def vote_state(r: SearchResult) -> dict[str, Any]:
    """What record_user_feedback() needs to save a vote on one of these results."""
    candidates = {}
    for _, row in r.shown.iterrows():
        judgement = r.judgements.get(int(row.fatwa_id))
        candidates[int(row.fatwa_id)] = {
            "source": row.source,
            "title": row.title,
            "answer": row.answer,
            "reranker_score": float(row.reranker_score),
            "laya_verdict": judgement.verdict if judgement else None,
            "laya_prob": judgement.probabilities.get("answers-it") if judgement else None,
        }
    return {"query": r.query, "search_query": r.search_query, "candidates": candidates}


def _connect_search(c: SimpleNamespace, engine: SearchEngine) -> None:
    def search(query, *settings, progress=gr.Progress(track_tqdm=True)):
        *settings, lang = settings
        if not (query or "").strip():
            yield I18N[lang]["empty_query"], EMPTY_PIPELINE, EMPTY_TABLE, EMPTY_TABLE, render_empty_results(lang), "", {}
            return

        def show_progress(stage: str) -> None:
            share, arabic, english = PROGRESS[stage]
            progress(share, desc=arabic if lang == "ar" else english)

        progress(0.05, desc=PROGRESS["rewrite"][1 if lang == "ar" else 2])
        yield I18N[lang]["loading_query"], EMPTY_PIPELINE, EMPTY_TABLE, EMPTY_TABLE, render_loading_results(lang), "", {}

        options = _options(*settings)
        result = engine.search(query, options, show_progress)
        if result.errors:
            gr.Warning(
                esc(error_modal_html(result.errors, result.query, result.steps, result.failure)),
                duration=None, title="Error — copy and send to the AI",
            )
        yield *render_result(result, options.judge is not None, lang), vote_state(result)

    c.query.submit(
        fn=search,
        inputs=[c.query, *_search_inputs(c), c.lang],
        outputs=[c.query_info, c.stats_html, c.retrieval_html, c.rerank_html, c.results_html, c.error_text, c.search_state],
        show_progress="full",
    )


def _connect_feedback(c: SimpleNamespace, settings: Settings) -> None:
    def handle_modal_feedback(search_state: dict[str, Any], payload_str: str) -> None:
        if not payload_str or not search_state:
            return
        try:
            vote = json.loads(payload_str)
            record_user_feedback(
                settings.data_dir, search_state, str(vote.get("fid")), vote.get("type", "up"), vote.get("comment", "")
            )
        except Exception as e:
            print(f"Error handling modal feedback: {e}")

    c.fb_trigger.click(
        fn=handle_modal_feedback, inputs=[c.search_state, c.fb_payload], outputs=[], show_progress="hidden"
    )


# --- Language and settings ---


def _connect_language(c: SimpleNamespace, engine: SearchEngine) -> None:
    n_fatwas, available_scholars = len(engine.corpus.df), engine.scholars

    def toggle_language(current_l: str, current_q_info: str, current_res: str):
        new_l = "en" if current_l == "ar" else "ar"
        q_info_up = gr.update()
        if not current_q_info or "fq-empty-sm" in current_q_info:
            q_info_up = gr.update(value=I18N[new_l]["empty_query"])
        res_up = gr.update()
        if not current_res or "fq-empty-title" in current_res:
            res_up = gr.update(value=render_empty_results(new_l))
        return (
            new_l,
            gr.update(value=I18N[new_l]["lang_btn"]),
            gr.update(value=render_brand_html(new_l, n_fatwas, len(available_scholars))),
            gr.update(placeholder=I18N[new_l]["placeholder"], rtl=(new_l == "ar")),
            gr.update(
                label=I18N[new_l]["search_mode_label"],
                choices=SEARCH_MODES if new_l == "ar" else SEARCH_MODES_EN,
            ),
            gr.update(label=I18N[new_l]["x_per_scholar_label"]),
            gr.update(label=I18N[new_l]["show_n_label"]),
            gr.update(label=I18N[new_l]["scholars_label"]),
            gr.update(value=I18N[new_l]["settings_btn"]),
            gr.update(
                label=I18N[new_l]["filter_title"],
                info=I18N[new_l]["filter_info"],
                choices=[(I18N[new_l]["verdict_answers"], "answers-it"), (I18N[new_l]["verdict_does_not_answer"], "does-not-answer")],
            ),
            gr.update(value=render_sidebar_header(new_l)),
            q_info_up,
            res_up,
        )

    c.lang_btn.click(
        fn=toggle_language,
        inputs=[c.lang, c.query_info, c.results_html],
        outputs=[
            c.lang, c.lang_btn, c.brand_html, c.query, c.search_mode, c.x_per_scholar, c.show_n, c.selected_scholars,
            c.settings_btn, c.filter_verdicts, c.sidebar_header, c.query_info, c.results_html,
        ],
        show_progress="hidden",
        js="""() => {
            window._currentLang = (window._currentLang === 'en') ? 'ar' : 'en';
        }""",
    )


def _connect_settings(c: SimpleNamespace) -> None:
    c.settings_btn.click(
        lambda is_open: (not is_open, gr.Sidebar(open=not is_open)),
        inputs=c.sidebar_open, outputs=[c.sidebar_open, c.sidebar], show_progress="hidden",
    )
    c.sidebar.expand(lambda: True, outputs=c.sidebar_open, show_progress="hidden")
    c.sidebar.collapse(lambda: False, outputs=c.sidebar_open, show_progress="hidden")

    c.search_mode.change(
        lambda mode: (
            gr.update(visible=(mode == SEARCH_MODE_PER_SCHOLAR)),
            gr.update(visible=(mode == SEARCH_MODE_OVERALL)),
        ),
        inputs=c.search_mode, outputs=[c.x_per_scholar, c.show_n], show_progress="hidden",
    )

    # An optional feature shows its provider and model only when it is on
    for enabled, details in (
        (c.rewrite_enabled, c.rewrite_opts), (c.judge_enabled, c.judge_opts),
        (c.consensus_enabled, c.consensus_opts), (c.summary_enabled, c.summary_opts),
    ):
        enabled.change(lambda on: gr.update(visible=on), inputs=enabled, outputs=details, show_progress="hidden")

    def models_of(provider: str):
        return gr.update(choices=models_for(provider), value=default_model_for(provider))

    c.rewrite_provider.change(models_of, inputs=c.rewrite_provider, outputs=c.rewrite_model)
    c.judge_provider.change(
        lambda p: (models_of(p), gr.update(visible=(p == PROVIDER_LAYA))),
        inputs=c.judge_provider, outputs=[c.judge_model, c.laya_threshold],
    )
    c.consensus_provider.change(models_of, inputs=c.consensus_provider, outputs=c.consensus_model)
    c.summary_provider.change(models_of, inputs=c.summary_provider, outputs=c.summary_model)

    c.retrieve_k.change(
        lambda k, rp: gr.update(maximum=int(k), value=min(int(rp), int(k))),
        inputs=[c.retrieve_k, c.rerank_pool], outputs=c.rerank_pool,
    )
    c.rerank_pool.change(
        lambda rp, sn: gr.update(maximum=int(rp), value=min(int(sn), int(rp))),
        inputs=[c.rerank_pool, c.show_n], outputs=c.show_n,
    )

    defaults = {
        c.rewrite_enabled: False, c.rewrite_provider: PROVIDER_GEMINI, c.rewrite_model: default_model_for(PROVIDER_GEMINI),
        c.judge_enabled: True, c.judge_provider: PROVIDER_LAYA, c.judge_model: default_model_for(PROVIDER_LAYA),
        c.laya_threshold: gr.update(value=DEFAULT_LAYA_THRESHOLD, visible=True),
        c.consensus_enabled: False, c.consensus_provider: PROVIDER_GEMINI, c.consensus_model: default_model_for(PROVIDER_GEMINI),
        c.summary_enabled: False, c.summary_provider: PROVIDER_GEMINI, c.summary_model: default_model_for(PROVIDER_GEMINI),
        c.retrieve_k: DEFAULT_RETRIEVE_K, c.rerank_pool: DEFAULT_RERANK_POOL, c.show_n: DEFAULT_SHOW_N,
        c.max_candidate_chars: DEFAULT_MAX_CANDIDATE_CHARS, c.min_rerank_score: None, c.filter_verdicts: list(VERDICTS),
    }

    def reset_settings(lang: str = "ar"):
        return tuple(defaults.values())

    c.reset_btn.click(reset_settings, inputs=[c.lang], outputs=list(defaults), show_progress="hidden")
