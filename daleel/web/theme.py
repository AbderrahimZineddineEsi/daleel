"""Colours and fonts of the page. The CSS is in static/style.css."""
import gradio as gr

_GREEN = gr.themes.Color(
    name="fq_green",
    c50="#eef7f3", c100="#d8ece4", c200="#b2d9c9", c300="#82c0aa", c400="#51a28a",
    c500="#2e8670", c600="#1d6c5a", c700="#17594a", c800="#13483c", c900="#0f3a31", c950="#08231d",
)

THEME = gr.themes.Base(
    primary_hue=_GREEN,
    secondary_hue=_GREEN,
    neutral_hue=gr.themes.colors.stone,
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.Font("Manrope"), gr.themes.Font("IBM Plex Sans Arabic"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.Font("JetBrains Mono"), "ui-monospace", "Consolas", "monospace"],
).set(
    body_background_fill="var(--fq-bg)",
    body_background_fill_dark="var(--fq-bg)",
    button_primary_background_fill="var(--fq-accent)",
    button_primary_background_fill_hover="var(--fq-accent-ink)",
    button_primary_background_fill_dark="var(--fq-accent)",
    button_primary_background_fill_hover_dark="var(--fq-accent-ink)",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#06130f",
)
