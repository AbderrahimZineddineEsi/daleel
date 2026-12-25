"""Optional: an Arabic summary of what each scholar said."""
from __future__ import annotations

from typing import Any

import pandas as pd

from ..config import OPENROUTER_API_KEY_ENV, require_api_key
from ..llm import PROVIDER_GEMINI, format_fatwas, gemini_generate, openrouter_chat


def summarize_opinions(provider: str, model: str, user_query: str, fatwas: pd.DataFrame) -> tuple[str, dict[str, Any]]:
    if provider == PROVIDER_GEMINI:
        prompt = (
            f"السؤال: {user_query}\n\n"
            f"فتاوى العلماء المعثور عليها:\n{format_fatwas(fatwas)}\n\n"
            "المطلوب: قدم خلاصة فقهية جامعة وموجزة ودقيقة باللغة العربية تبين موقف كل شيخ أو هيئة إفتاء من المسألة. "
            "اذكر أوجه الاتفاق والاختلاف (إن وجدت)، وانسب كل قول إلى قائله بأمانة ودقة واختصار، وبأسلوب علمي رصين."
        )
        text, usage = gemini_generate(model, prompt)
        return text.strip(), usage

    sys_prompt = (
        "أنت باحث ومساعد متخصص في الفقه الإسلامي المقارن. "
        "مهمتك صياغة خلاصة فقهية موجزة ودقيقة باللغة العربية تبين موقف كل شيخ أو هيئة إفتاء من المسألة المعروضة في الفتاوى المرفقة. "
        "اذكر أوجه الاتفاق والاختلاف (إن وجدت)، وانسب كل قول إلى قائله بأمانة ودقة واختصار، وبأسلوب علمي رصين."
    )
    user_prompt = (
        f"السؤال: {user_query}\n\n"
        f"فتاوى العلماء المعثور عليها:\n{format_fatwas(fatwas)}\n\n"
        "المطلوب: قدم الخلاصة الفقهية الجامعة مع نسبة كل حكم إلى صاحبه."
    )
    text, usage = openrouter_chat(
        require_api_key(OPENROUTER_API_KEY_ENV), model, sys_prompt, user_prompt, expect_json=False
    )
    return text.strip(), usage
