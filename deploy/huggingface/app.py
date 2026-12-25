"""The public demo on Hugging Face Spaces (ZeroGPU: a GPU is lent for the seconds a search takes)."""
import os
from pathlib import Path

os.environ["DALEEL_EXTRA_AUTHORS"] = ""  # only the public written corpus

import spaces  # noqa: E402  (must come before torch)

from daleel import config  # noqa: E402
from daleel.corpus import download_corpus  # noqa: E402
from daleel.engine import SearchEngine  # noqa: E402
from daleel.stages.judge import get_laya_agent  # noqa: E402
from daleel.web.page import build_ui, page_css  # noqa: E402
from daleel.web.theme import THEME  # noqa: E402

settings = config.Settings(Path("data"), "cuda", "cuda", "cuda", warmup=False, public_demo=True)
download_corpus(settings.data_dir)
engine = SearchEngine.load(settings)
get_laya_agent(device="cuda")  # ZeroGPU wants every model loaded at start


@spaces.GPU(duration=30)
def search_on_gpu(query, options):
    return SearchEngine.search(engine, query, options)


# The page's progress callback cannot be sent to the GPU process, so the demo does without it
engine.search = lambda query, options, progress=None: search_on_gpu(query, options)
build_ui(engine, settings).launch(theme=THEME, css=page_css(settings))
