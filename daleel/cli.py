"""The command line: python app.py [options]."""
from __future__ import annotations

import argparse
from pathlib import Path
import webbrowser

import torch

from .config import DEFAULT_DATA_DIR, Settings
from .corpus import download_corpus, sync_hf_extra_datasets
from .engine import SearchEngine
from .web.page import build_ui, page_css
from .web.theme import THEME


def default_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Arabic Fatwa Q&A: semantic search and reranking over trusted Islamic fatwas."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Folder with cleaned CSV + embeddings.pt + metadata.json.",
    )
    parser.add_argument("--no-download", action="store_true", help="Do not fetch missing data files from Hugging Face.")
    parser.add_argument("--embedder-device", choices=["cpu", "cuda", "auto"], default="cpu", help="Embedder device.")
    parser.add_argument("--reranker-device", choices=["auto", "cuda", "cpu"], default="auto", help="Reranker device.")
    parser.add_argument("--judge-device", choices=["auto", "cuda", "cpu"], default="auto", help="Judge device for local Laya model.")
    parser.add_argument("--no-warmup", action="store_true", help="Skip the startup warmup query.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Port (default 7860).")
    parser.add_argument("--share", action="store_true", help="Create a temporary public *.gradio.live link.")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open a browser tab.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.no_download:
        download_corpus(args.data_dir)
        sync_hf_extra_datasets(args.data_dir)

    settings = Settings(
        data_dir=args.data_dir,
        device_embedder=default_device(args.embedder_device),
        device_reranker=default_device(args.reranker_device),
        device_judge=default_device(args.judge_device),
        warmup=not args.no_warmup,
    )
    demo = build_ui(SearchEngine.load(settings), settings)

    url = f"http://{args.host}:{args.port}"
    print(f"\nFatwa Search running on {url}")
    if not args.no_browser and not args.share:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    launch_kw = {"server_name": args.host, "server_port": args.port, "share": args.share, "inbrowser": False}
    try:
        demo.launch(**launch_kw, theme=THEME, css=page_css(settings))
    except TypeError:  # older Gradio versions take the theme and CSS elsewhere
        demo.launch(**launch_kw)
    return 0
