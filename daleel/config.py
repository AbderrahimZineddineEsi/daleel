"""Settings: file locations, models, limits and API keys. Nothing here loads a model."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
# Next to app.py, or in the current folder when daleel is installed as a package
DEFAULT_DATA_DIR = Path(os.environ.get("FATWA_DATA_DIR") or (PROJECT_DIR if (PROJECT_DIR / "app.py").exists() else Path.cwd()) / "data")


def load_env_files() -> None:
    for env_path in [PROJECT_DIR / ".env", Path(".env")]:
        if not env_path.exists():
            continue
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("'\"")
                    if key and key not in os.environ:
                        os.environ[key] = val
        except Exception:
            pass


load_env_files()

# --- Corpus ---
DATA_REPO_ID = os.environ.get("FATWA_DATA_REPO", "ZenoAbderrahim/binbaz_fatwas_rag")
MULTI_SCHOLAR_DATA_FILES = [
    "multi_scholar_clean.csv",
    "qwen3_06b_multi_scholar_embeddings.pt",
    "multi_scholar_metadata.json",
]
BINBAZ_DATA_FILES = [
    "binbaz_clean.csv",
    "qwen3_06b_title_answer_embeddings.pt",
    "embedding_metadata.json",
]

# Scholars (exact values of the `source` column) that are searchable/displayed.
# Smaller sources are excluded because their corpora are too small:
# Abdullah al-Manee (233 fatwas), Abdulaziz Aal ash-Sheikh (135), Saleh bin Humaid (48).
# Re-enable any of them by adding their `source` name here. Filtering happens at
# load time only; data files and embeddings on disk are untouched.
# The scholars of data/extra/ datasets (e.g. fatwas transcribed from YouTube by Tadqeeq) are always searchable.
INCLUDED_SCHOLARS = ["Ibn Baz", "Ibn Uthaymeen", "Al-Lajnah Ad-Daimah", "Saleh Al-Fawzan"]

EXTRA_DATASETS_DIRNAME = "extra"
# Hugging Face datasets tagged this way (made by Tadqeeq's YouTube notebook) are downloaded into data/extra/hf/.
# DALEEL_EXTRA_AUTHORS: comma-separated HF users whose tagged datasets are loaded ("" turns discovery off);
# DALEEL_EXTRA_DATASETS: extra repo ids to load whatever their tag. Private datasets need HF_TOKEN.
HF_EXTRA_TAG = "daleel-fatwas"
HF_EXTRA_AUTHORS = os.environ.get("DALEEL_EXTRA_AUTHORS", "ZenoAbderrahim")
HF_EXTRA_DATASETS = os.environ.get("DALEEL_EXTRA_DATASETS", "")

# --- Models ---
EMBEDDER_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDER_MAX_SEQ_LENGTH = 1024
RERANKER_MODEL_NAME = "ALJIACHI/Mizan-Rerank-v3-Turbo"
RERANKER_MAX_LENGTH = 2048
RERANKER_BATCH_SIZE = 16
RERANKER_SMALL_GPU_BATCH_SIZE = 4  # GPUs under 6 GB
LAYA_MODELS = [
    "ZenoAbderrahim/laya-multilingual-fatwa-relevance",
    "convaiinnovations/laya-multilingual",
]
DEFAULT_LAYA_MODEL = LAYA_MODELS[0]
# Optimal Macro F1 operating point for M6 on the 1,000-pair Slice C benchmark (0.830 MF1, 0/165 easy-neg FPs)
DEFAULT_LAYA_THRESHOLD = float(os.environ.get("DALEEL_LAYA_THRESHOLD", "0.30"))

# --- Search defaults ---
SEARCH_MODE_PER_SCHOLAR = "per_scholar"
SEARCH_MODE_OVERALL = "overall"
DEFAULT_RETRIEVE_K = 20
MAX_RETRIEVE_K = 200
DEFAULT_RERANK_POOL = 20
DEFAULT_SHOW_N = 5
DEFAULT_X_PER_SCHOLAR = 2
DEFAULT_MAX_CANDIDATE_CHARS = 3000

# --- API keys ---
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"
# API keys typed in Settings, for the current search only. They must not go into os.environ: with --share or --host
# several people use one process, and one visitor's key would then pay for everybody's searches.
_REQUEST_KEYS: ContextVar[dict[str, str]] = ContextVar("request_keys", default={})


def find_api_key(env_name: str) -> str:
    """The key to use: the one typed for this search, then the environment / .env."""
    return _REQUEST_KEYS.get().get(env_name, "") or os.getenv(env_name, "").strip()


def use_request_keys(gemini: str = "", openrouter: str = "") -> None:
    """Remember the keys typed for the current search."""
    _REQUEST_KEYS.set({GEMINI_API_KEY_ENV: gemini.strip(), OPENROUTER_API_KEY_ENV: openrouter.strip()})


def require_api_key(env_name: str) -> str:
    key = find_api_key(env_name)
    if not key:
        raise RuntimeError(f"{env_name} is not set. Put it in .env, export it, or enter it in Settings.")
    return key


@dataclass
class Settings:
    data_dir: Path
    device_embedder: str = "cpu"
    device_reranker: str = "cpu"
    device_judge: str = "cpu"
    warmup: bool = True
    public_demo: bool = False  # hides what a public page must not offer: typing API keys, and votes (its disk is wiped)
