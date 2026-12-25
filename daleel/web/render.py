"""Turns results into HTML. Text from a fatwa, a user or a model always goes through esc()."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import pandas as pd

from ..schemas import CONSENSUS_AGREE, CONSENSUS_DISAGREE, CONSENSUS_PARTIAL, VERDICTS, ConsensusVerdict, FatwaJudgement, Stat
from .i18n import (
    CONSENSUS_ICONS, CONSENSUS_LABELS, CONSENSUS_LABELS_AR, I18N, VERDICT_ICONS, VERDICT_LABELS, VERDICT_LABELS_AR,
)

STATIC = Path(__file__).parent / "static"
COPY_JS = (STATIC / "copy_answer.js").read_text(encoding="utf-8")

BRAND_MARK = """
<svg class="fq-mark" viewBox="0 0 44 44" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="22" cy="22" r="21" stroke="currentColor" stroke-width="2"/>
  <path d="M22 6 L25 18 L37 22 L25 26 L22 38 L19 26 L7 22 L19 18 Z" class="gold"/>
  <circle cx="22" cy="22" r="3" fill="currentColor"/>
</svg>
"""

EMPTY_PIPELINE = '<div class="fq-empty-sm">Pipeline statistics appear here after your first search.</div>'
EMPTY_TABLE = '<div class="fq-empty-sm">No data yet.</div>'


def esc(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def js_arg(value: Any) -> str:
    """A string argument for an inline onclick. The browser decodes HTML entities before it runs the script, so esc()
    alone would let a quote in a title end the string: make it a JSON string first, then escape that for HTML."""
    return esc(json.dumps(str(value), ensure_ascii=False))


def verdict_badge_class(verdict: str) -> str:
    return {
        "answers-it": "good",
        "does-not-answer": "bad",
        "related-only": "warn",
        "unrelated": "bad",
    }.get(verdict, "neutral")


def consensus_badge_class(consensus: str) -> str:
    return {
        CONSENSUS_AGREE: "good",
        CONSENSUS_PARTIAL: "warn",
        CONSENSUS_DISAGREE: "bad",
    }.get(consensus, "neutral")


def _safe_url(url: Any) -> str:
    url = str(url or "").strip()
    return url if re.match(r"^https?://", url, re.IGNORECASE) else ""


def _fmt_conf(conf: Any) -> str:
    if isinstance(conf, (int, float)):
        return f"{conf:.2f}"
    return esc(conf) if conf else "—"


def render_markdown_safe(text: str) -> str:
    """Render LLM markdown (headings, bold, lists) to HTML with raw HTML disabled."""
    from markdown_it import MarkdownIt

    return MarkdownIt("commonmark", {"html": False}).render(text or "")


def render_consensus_box(consensus: ConsensusVerdict | None, summary: str | None, lang: str = "ar") -> str:
    if not consensus and not summary:
        return ""

    parts = []
    if consensus and consensus.consensus != "unknown":
        badge_cls = consensus_badge_class(consensus.consensus)
        if lang == "ar":
            badge_lbl = CONSENSUS_LABELS_AR.get(consensus.consensus, consensus.consensus)
        else:
            badge_lbl = CONSENSUS_LABELS.get(consensus.consensus, consensus.consensus)
        icon = CONSENSUS_ICONS.get(consensus.consensus, "")
        conf_str = f" · confidence {_fmt_conf(consensus.confidence)}" if (lang == "en" and consensus.confidence is not None) else (
            f" · مستوى الثقة {_fmt_conf(consensus.confidence)}" if consensus.confidence is not None else ""
        )
        parts.append(
            f'<div class="fq-consensus-head">'
            f'<span class="fq-badge {badge_cls}"><b>{icon}</b> {esc(badge_lbl)}</span>'
            f'<span class="fq-conf">{conf_str}</span>'
            f'</div>'
        )
        if consensus.explanation:
            parts.append(
                f'<div class="fq-consensus-exp fq-ar" dir="rtl">{esc(consensus.explanation)}</div>'
            )

    if summary and summary.strip():
        parts.append(
            f'<div class="fq-summary-block">'
            f'<div class="fq-label">{I18N[lang]["summary_title"]}</div>'
            f'<div class="fq-summary-text fq-ar fq-md" dir="rtl">{render_markdown_safe(summary)}</div>'
            f'</div>'
        )

    if not parts:
        return ""
    return '<section class="fq-consensus-box">' + "".join(parts) + "</section>"


def render_query_panel(
    user_query, search_query, rewrite, errors, judge_map, judge_enabled, consensus_verdict=None, lang="ar"
) -> str:
    asked_lbl = "سألت" if lang == "ar" else "You asked"
    searched_lbl = "تم البحث بصيغة" if lang == "ar" else "Searched as"
    rows = [
        f'<div class="fq-qrow"><span class="fq-qlabel">{asked_lbl}</span>'
        f'<span class="fq-qtext" dir="auto">{esc(user_query)}</span></div>'
    ]
    if (search_query or "").strip() != (user_query or "").strip():
        rows.append(
            f'<div class="fq-qrow"><span class="fq-qlabel">{searched_lbl}</span>'
            f'<span class="fq-qtext fq-ar" dir="auto">{esc(search_query)}</span></div>'
        )

    chips = []
    if rewrite is not None:
        chips.append(f'<span class="fq-chip">{esc(rewrite.language)}</span>')
        rewrite_lbl = ("تمت إعادة الصياغة" if rewrite.changed else "كما هو") if lang == "ar" else ("rewritten" if rewrite.changed else "kept as is")
        chips.append(f'<span class="fq-chip">{rewrite_lbl}</span>')

    if consensus_verdict and consensus_verdict.consensus != "unknown":
        cls_name = consensus_badge_class(consensus_verdict.consensus)
        icon = CONSENSUS_ICONS.get(consensus_verdict.consensus, "")
        c_lbl = CONSENSUS_LABELS_AR.get(consensus_verdict.consensus, consensus_verdict.consensus) if lang == "ar" else CONSENSUS_LABELS.get(consensus_verdict.consensus, consensus_verdict.consensus)
        chips.append(f'<span class="fq-pill {cls_name}">{icon} {c_lbl}</span>')

    if judge_enabled and judge_map:
        counts: dict[str, int] = {}
        for j in judge_map.values():
            counts[j.verdict] = counts.get(j.verdict, 0) + 1
        for v in VERDICTS:
            if counts.get(v):
                v_lbl = VERDICT_LABELS_AR[v] if lang == "ar" else VERDICT_LABELS[v]
                chips.append(
                    f'<span class="fq-pill {verdict_badge_class(v)}">'
                    f"{VERDICT_ICONS[v]} {counts[v]} · {v_lbl}</span>"
                )
    if chips:
        rows.append('<div class="fq-qchips">' + "".join(chips) + "</div>")

    if errors:
        err_title = f"{len(errors)} مشكلة" if lang == "ar" else f"{len(errors)} issue{'s' if len(errors) != 1 else ''}"
        err_hint = "تفاصيل الخطأ الكاملة في تبويب <b>التشخيص</b>." if lang == "ar" else "Full traceback is in the <b>Debug</b> tab."
        items = "".join(f"<li>{esc(e)}</li>" for e in errors)
        rows.append(
            '<div class="fq-alert" role="alert">'
            f'<div class="fq-alert-title">{err_title}</div>'
            f"<ul>{items}</ul>"
            f'<div class="fq-alert-hint">{err_hint}</div></div>'
        )
    return '<section class="fq-query-panel">' + "".join(rows) + "</section>"


def render_pipeline(steps: list[Stat], lang: str = "ar") -> str:
    real = [s for s in steps if s.label != "Total"]
    total = next((s for s in steps if s.label == "Total"), None)
    total_s = total.seconds if total else sum(s.seconds for s in real)
    denom = total_s if total_s > 0 else 1.0
    tok_in = sum(s.prompt for s in real)
    tok_out = sum(s.completion for s in real)
    cost = sum(s.cost for s in real)
    aborted = bool(total and total.note == "aborted")

    lbl_time = "إجمالي الوقت" if lang == "ar" else "Total time"
    lbl_e2e = ("ملغى" if aborted else "كامل المعالجة") if lang == "ar" else ("aborted" if aborted else "end to end")
    lbl_tokens = "التوكنز" if lang == "ar" else "Tokens"
    lbl_tok_sub = f"{tok_in:,} مدخلات · {tok_out:,} مخرجات" if lang == "ar" else f"{tok_in:,} in · {tok_out:,} out"
    lbl_cost = "التكلفة التقديرية" if lang == "ar" else "Est. cost"
    lbl_cost_sub = "نداءات LLM فقط" if lang == "ar" else "LLM calls only"

    kpis = (
        f'<div class="fq-kpi"><div class="fq-kpi-label">{lbl_time}</div>'
        f'<div class="fq-kpi-value">{total_s:.2f}<small>s</small></div>'
        f'<div class="fq-kpi-sub">{lbl_e2e}</div></div>'
        f'<div class="fq-kpi"><div class="fq-kpi-label">{lbl_tokens}</div>'
        f'<div class="fq-kpi-value">{tok_in + tok_out:,}</div>'
        f'<div class="fq-kpi-sub">{lbl_tok_sub}</div></div>'
        f'<div class="fq-kpi"><div class="fq-kpi-label">{lbl_cost}</div>'
        f'<div class="fq-kpi-value">{f"${cost:.6f}" if cost > 0 else "—"}</div>'
        f'<div class="fq-kpi-sub">{lbl_cost_sub}</div></div>'
    )

    items = []
    cursor = 0.0
    for i, s in enumerate(real, 1):
        state = "fail" if s.note == "failed" else "off" if s.note in ("disabled", "no candidates", "needs two scholars") else "ok"
        left = cursor / denom * 100
        width = max(s.seconds / denom * 100, 0.8) if s.seconds > 0 else 0
        cursor += s.seconds
        meta = []
        if s.model:
            meta.append(f'<span class="fq-chip mono">{esc(s.model)}</span>')
        if s.note:
            meta.append(f'<span class="fq-chip note {state}">{esc(s.note)}</span>')
        meta_html = "".join(meta)

        items.append(
            f'<li class="fq-pstep {state}">'
            f'<div class="fq-step-num">{i}</div>'
            f'<div class="fq-step-main">'
            f'<div class="fq-step-head"><div class="fq-step-name">{esc(s.label)}{meta_html}</div>'
            f'<div class="fq-step-time">{s.seconds:.2f}s</div></div>'
            f'<div class="fq-track"><span class="fq-fill" style="left:{left:.2f}%;width:{width:.2f}%"></span></div>'
            f"</div></li>"
        )

    return (
        f'<section class="fq-pipe">'
        f'<div class="fq-kpis">{kpis}</div>'
        f'<ol class="fq-psteps">{"".join(items)}</ol>'
        f"</section>"
    )


def error_modal_html(errors: list[str], user_query: str, steps: list[Stat], tb: str | None = None) -> str:
    body = [f"User query:\n  {user_query}\n\nErrors encountered:\n"]
    for e in errors:
        body.append(f"- {e}\n")
    if tb:
        body.append(f"\nTraceback:\n{tb}\n")
    return "\n".join(body)


def link_label_key(link: str | None) -> str:
    """The I18N key of a fatwa's source button: YouTube, archive.org (Tadqeeq's extra datasets) or a plain link."""
    if re.search(r"^https?://(www\.|m\.)?(youtube\.com|youtu\.be)/", link or "", re.IGNORECASE):
        return "youtube_link"
    if re.search(r"^https?://([\w-]+\.)*archive\.org/", link or "", re.IGNORECASE):
        return "archive_link"
    return "original_link"


def fatwa_card(
    row: pd.Series,
    judge: FatwaJudgement | None = None,
    rank: int = 0,
    is_true_label: bool = False,
    lang: str = "ar",
) -> str:
    categories = row.get("categories_list", []) or []
    tags = "".join(f'<span class="fq-cat fq-ar">{esc(cat)}</span>' for cat in categories)

    link = _safe_url(row.get("links", ""))
    orig_text = I18N[lang][link_label_key(link)]
    link_html = (
        f'<a class="fq-btn primary" href="{esc(link)}" target="_blank" rel="noopener noreferrer">{esc(orig_text)}</a>'
        if link
        else ""
    )

    r_rank = int(row.get("rerank_rank", rank or 1))
    e_rank = int(row.get("retrieval_rank", 1))
    delta = e_rank - r_rank
    move = ""
    if delta:
        move = f'<span class="fq-m move {"up" if delta > 0 else "down"}">{"▲" if delta > 0 else "▼"} {abs(delta)}</span>'

    edge = f" v-{verdict_badge_class(judge.verdict)}" if judge is not None else ""
    top = " top" if rank == 1 else ""
    best = f'<span class="fq-best">{I18N[lang]["best_match"]}</span>' if rank == 1 else ""
    open_attr = " open" if rank == 1 else ""  # only the best match starts expanded
    tl_class = " is-true-label" if is_true_label else ""

    scholar_label = esc(row.get("source", "Scholar"))
    fid = int(row['fatwa_id'])
    title_js = js_arg(row["title"])

    # Verdict badge (on the left of the sheikh's name in same round button style)
    verdict_badge_html = ""
    if judge is not None and judge.verdict:
        v_cls = verdict_badge_class(judge.verdict)
        v_icon = VERDICT_ICONS.get(judge.verdict, "•")
        v_text = I18N[lang]["verdict_answers"] if judge.verdict == "answers-it" else (
            I18N[lang]["verdict_does_not_answer"] if judge.verdict == "does-not-answer" else I18N[lang]["verdict_unknown"]
        )
        verdict_badge_html = f'<span class="fq-badge {v_cls}"><b>{v_icon}</b> {v_text}</span>'

    scholar_badge_html = f'<span class="fq-scholar-badge">{scholar_label}</span>'

    q_label = I18N[lang]["question_label"]
    ans_label = I18N[lang]["full_answer"]
    copy_label = I18N[lang]["copy_answer"]

    return f"""
    <article class="fq-card{top}{edge}{tl_class}">
      <header class="fq-card-head">
        <div class="fq-rank">{r_rank}</div>
        <div class="fq-card-main">
          <h3 class="fq-card-title fq-ar" dir="rtl">{esc(row['title'])}</h3>
          <div class="fq-card-meta">
            {best}
            {verdict_badge_html}
            {scholar_badge_html}
            {tags}
          </div>
        </div>
        <div class="fq-card-votes">
          <button type="button" class="fq-vote-btn up" onclick="openFeedbackModal({js_arg(fid)}, {js_arg("up")}, {title_js})" title="Answers it" aria-label="Answers it"></button>
          <button type="button" class="fq-vote-btn down" onclick="openFeedbackModal({js_arg(fid)}, {js_arg("down")}, {title_js})" title="Does not answer" aria-label="Does not answer"></button>
        </div>
      </header>
      <div class="fq-qblock"><div class="fq-label">{q_label}</div>
        <div class="fq-ar fq-question" dir="rtl">{esc(row['question'])}</div></div>
      <details class="fq-det"{open_attr}>
        <summary><span>{ans_label}</span></summary>
        <div class="fq-ar fq-answer-text" dir="rtl">{esc(row['answer'])}</div>
      </details>
      <div class="fq-card-foot">
        <div class="fq-metrics">
          <span class="fq-m" title="Fatwa id">id {fid}</span>
          <span class="fq-m" title="Embedding cosine score and retrieval rank">embed {float(row['embedding_score']):.3f} <i>#{e_rank}</i></span>
          <span class="fq-m" title="Reranker score">rerank {float(row.get('reranker_score', 0.0)):.3f}</span>{move}
        </div>
        <div class="fq-actions">
          <button type="button" class="fq-btn" onclick="{COPY_JS}">{copy_label}</button>{link_html}
        </div>
      </div>
    </article>
    """


def render_results_cards(
    display_rows: pd.DataFrame,
    judge_map: dict[int, FatwaJudgement] | None = None,
    judge_enabled: bool = False,
    consensus_box_html: str = "",
    lang: str = "ar",
) -> str:
    if display_rows is None or not len(display_rows):
        return (consensus_box_html + "\n" if consensus_box_html else "") + f'<p class="empty">{I18N[lang]["empty_failed"]}</p>'

    prefix = (consensus_box_html + "\n" if consensus_box_html else "")

    if not judge_enabled or not judge_map:
        cards_html = "\n".join(
            fatwa_card(row, None, int(row.get("rerank_rank", idx + 1)), lang=lang)
            for idx, (_, row) in enumerate(display_rows.iterrows())
        )
        return prefix + cards_html

    # Partition into True Labels (answers-it) and Other Candidates
    true_labels = []
    other_candidates = []

    for idx, (_, row) in enumerate(display_rows.iterrows()):
        fid = int(row.fatwa_id)
        j = judge_map.get(fid)
        rank = int(row.get("rerank_rank", idx + 1))
        if j and j.verdict == "answers-it":
            true_labels.append((row, j, rank))
        else:
            other_candidates.append((row, j, rank))

    sections = []

    if true_labels:
        # Group 1: Verified Direct Answers
        hdr_1 = (
            f'<div class="fq-section-header">'
            f'<div class="fq-sect-title">{I18N[lang]["sect_direct_answers"]}</div>'
            f'<span class="fq-badge good"><b>✓</b> {len(true_labels)}</span>'
            f'</div>'
        )
        cards_1 = "\n".join(
            fatwa_card(row, j, rank, is_true_label=True, lang=lang)
            for row, j, rank in true_labels
        )
        sections.append(hdr_1 + "\n" + cards_1)

        if other_candidates:
            # Group 2: Other Candidates
            hdr_2 = (
                f'<div class="fq-section-header fq-sect-other">'
                f'<div class="fq-sect-title">{I18N[lang]["sect_other_candidates"]}</div>'
                f'<span class="fq-badge neutral">{len(other_candidates)}</span>'
                f'</div>'
            )
            cards_2 = "\n".join(
                fatwa_card(row, j, rank, is_true_label=False, lang=lang)
                for row, j, rank in other_candidates
            )
            sections.append(hdr_2 + "\n" + cards_2)
    else:
        # 0 True Labels: show section header with count and all candidates
        hdr_0 = (
            f'<div class="fq-section-header">'
            f'<div class="fq-sect-title">{I18N[lang]["sect_all_candidates"]}</div>'
            f'<span class="fq-badge neutral">{len(display_rows)}</span>'
            f'</div>'
        )
        cards_0 = "\n".join(
            fatwa_card(row, judge_map.get(int(row.fatwa_id)), int(row.get("rerank_rank", idx + 1)), is_true_label=False, lang=lang)
            for idx, (_, row) in enumerate(display_rows.iterrows())
        )
        sections.append(hdr_0 + "\n" + cards_0)

    return prefix + "\n".join(sections)


def render_empty_results(lang: str = "ar") -> str:
    title = I18N[lang]["empty_results_title"]
    desc = I18N[lang]["empty_results_desc"]
    return (
        f'<div class="fq-empty"><div class="fq-empty-title">{title}</div>'
        f'<div class="fq-empty-text">{desc}</div></div>'
    )


def render_loading_results(lang: str = "ar") -> str:
    title = I18N[lang]["loading_results_title"]
    return (
        f'<div class="fq-empty"><div class="fq-spin" style="margin:0 auto 12px"></div>'
        f'<div class="fq-empty-title">{title}</div></div>'
    )


def render_brand_html(lang: str, n_fatwas: int, n_scholars: int) -> str:
    title = I18N[lang]["title"]
    tagline = I18N[lang]["tagline_fmt"].format(n=n_fatwas, scholars=n_scholars)
    return (
        f"<div class='fq-brand'>{BRAND_MARK}<div><div class='fq-name'>{title}</div>"
        f"<div class='fq-tagline'>{tagline}</div></div></div>"
    )


def render_sidebar_header(lang: str) -> str:
    title = I18N[lang]["settings_title"]
    sub = I18N[lang]["settings_sub"]
    return (
        f"<div class='fq-side-title'>{title}</div>"
        f"<div class='fq-side-sub'>{sub}</div>"
    )


def render_modal_html() -> str:
    return """
    <div id="fq-feedback-modal" class="fq-modal-overlay" style="display:none;" onclick="if(event.target===this)closeFeedbackModal()">
      <div class="fq-modal-dialog">
        <div class="fq-modal-head">
          <h4 id="fq-modal-title"></h4>
          <button type="button" class="fq-modal-close" onclick="closeFeedbackModal()">&times;</button>
        </div>
        <div class="fq-modal-body">
          <p id="fq-modal-desc"></p>
          <div id="fq-modal-fatwa-info" class="fq-modal-fatwa-info"></div>
          <textarea id="fq-modal-comment" class="fq-modal-input" rows="3"></textarea>
        </div>
        <div class="fq-modal-foot">
          <button type="button" class="fq-btn-cancel" onclick="closeFeedbackModal()" id="fq-modal-cancel-btn">إلغاء</button>
          <button type="button" class="fq-btn primary" onclick="submitFeedbackModal()" id="fq-modal-submit-btn">إرسال التقييم</button>
        </div>
      </div>
    </div>
    <div id="fq-toast" class="fq-toast"></div>
    """


def dataframe_for_display(rows: pd.DataFrame, judge_map: dict[int, FatwaJudgement] | None = None) -> pd.DataFrame:
    if not len(rows):
        return pd.DataFrame()
    out = pd.DataFrame()
    if "rerank_rank" in rows.columns:
        out["Rerank #"] = rows["rerank_rank"]
    if "retrieval_rank" in rows.columns:
        out["Retrieval #"] = rows["retrieval_rank"]
    if "source" in rows.columns:
        out["Scholar"] = rows["source"]
    out["Title"] = rows["title"]
    if "reranker_score" in rows.columns:
        out["Rerank score"] = rows["reranker_score"].map(lambda v: f"{float(v):.3f}")
    if "embedding_score" in rows.columns:
        out["Cosine"] = rows["embedding_score"].map(lambda v: f"{float(v):.3f}")
    if judge_map is not None:
        out["Verdict"] = rows["fatwa_id"].map(
            lambda fid: (judge_map[int(fid)].verdict if int(fid) in judge_map else "—")
        )
    return out


def df_to_html(df: Any) -> str:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return EMPTY_TABLE
    headers = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            val = row[c]
            cls = " fq-ar" if c in ("Title", "title") else ""
            cells.append(f"<td class='{cls}'>{esc(val)}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return (
        f"<div class='fq-tbl-wrap'><table class='fq-tbl'>"
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )
