"""The fatwas and their embeddings: downloading, loading, and adding extra (YouTube) datasets."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import (
    BINBAZ_DATA_FILES, DATA_REPO_ID, EXTRA_DATASETS_DIRNAME, HF_EXTRA_AUTHORS, HF_EXTRA_DATASETS, HF_EXTRA_TAG,
    INCLUDED_SCHOLARS, MULTI_SCHOLAR_DATA_FILES,
)


def parse_categories(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (ValueError, SyntaxError):
        pass
    return [x.strip() for x in re.split(r"[,;]", text) if x.strip()]


def sync_hf_extra_datasets(data_dir: Path) -> None:
    """Download the Daleel part of every run of every tagged dataset (runs/<run>/daleel/: clean.csv + embeddings.pt)
    and its exclusions.json (rows hidden from Daleel) into data/extra/hf/<owner>__<name>/. Only new or changed files
    are fetched; offline, the copies on disk are used."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    repos = {r.strip() for r in HF_EXTRA_DATASETS.split(",") if r.strip()}
    for author in (x.strip() for x in HF_EXTRA_AUTHORS.split(",") if x.strip()):
        try:
            repos |= {d.id for d in api.list_datasets(author=author, filter=HF_EXTRA_TAG)}
        except Exception as e:
            print(f"Notice: could not list {author}'s Daleel datasets ({type(e).__name__}); using what is on disk.")
    for repo in sorted(repos):
        try:
            snapshot_download(repo, repo_type="dataset", local_dir=data_dir / EXTRA_DATASETS_DIRNAME / "hf" / repo.replace("/", "__"),
                              allow_patterns=["dataset.json", "exclusions.json", "runs/*/daleel/clean.csv",
                                              "runs/*/daleel/embeddings.pt", "runs/*/daleel/metadata.json"])
            print(f"Synced extra dataset {repo}")
        except Exception as e:
            print(f"Notice: could not sync {repo} ({type(e).__name__}: {str(e)[:120]}); using what is on disk.")


def excluded_links(extra_root: Path) -> set[str]:
    """Every link in any exclusions.json under data/extra/ ({"links": {"<link>": {"reason", "at"}}}; an HF dataset
    keeps it at its root, data/extra/hf/<owner>__<name>/exclusions.json). The union applies to every extra folder,
    so a hand-made copy of the same videos (data/extra/fawzan_youtube/) is hidden too."""
    out: set[str] = set()
    for path in sorted(p for p in extra_root.rglob("exclusions.json") if ".cache" not in p.parts):
        try:
            out |= {str(k) for k in (json.loads(path.read_text(encoding="utf-8")).get("links") or {})}
        except (OSError, ValueError, AttributeError) as e:
            print(f"Notice: could not read {path} ({type(e).__name__}); nothing excluded there.")
    return out


def append_extra_datasets(
    data_dir: Path, df: pd.DataFrame, embeddings: torch.Tensor
) -> tuple[pd.DataFrame, torch.Tensor, list[str]]:
    """Append every extra dataset found under data/extra/ (any folder with clean.csv + embeddings.pt, same schema
    and embedder as the main corpus: data/extra/<name>/ by hand, data/extra/hf/<repo>/runs/<run>/daleel/ from the
    Hub) after the main corpus. Each keeps its own `source` (scholar); the third value returned lists them. A fatwa
    whose link is already loaded (the same video in two parts) is skipped, and so is one whose link is in any
    dataset's exclusions.json (matched against every extra folder). fatwa_id continues after the main corpus's ids
    so it stays unique."""
    extra_root = data_dir / EXTRA_DATASETS_DIRNAME
    if not extra_root.is_dir():
        return df, embeddings, []
    seen_links: set[str] = set()
    extra_sources: list[str] = []
    hidden = excluded_links(extra_root)
    folders = sorted({p.parent for p in extra_root.rglob("clean.csv") if ".cache" not in p.parts})
    for folder in folders:
        csv_path, emb_path = folder / "clean.csv", folder / "embeddings.pt"
        name = folder.relative_to(extra_root).as_posix()
        if not emb_path.exists():
            print(f"Skipping extra dataset {name}: needs clean.csv and embeddings.pt")
            continue
        extra_df = pd.read_csv(csv_path)
        extra_emb = torch.load(emb_path, map_location="cpu", weights_only=True).float()
        if extra_emb.ndim != 2 or extra_emb.shape != (len(extra_df), embeddings.shape[1]):
            raise ValueError(f"Extra dataset {folder.name}: embeddings {tuple(extra_emb.shape)} "
                             f"do not match {len(extra_df)} rows x {embeddings.shape[1]}")
        links = extra_df["links"].fillna("").astype(str) if "links" in extra_df.columns else pd.Series([""] * len(extra_df))
        excluded = links.isin(hidden) & (links != "")
        if excluded.any():
            print(f"Extra dataset {name}: {int(excluded.sum())} excluded (exclusions.json)")
        new = ((~links.isin(seen_links) & ~links.duplicated()) | (links == "")) & ~excluded
        seen_links |= set(links[new & (links != "")])
        mask = new.to_numpy().copy()
        extra_df, extra_emb = extra_df.loc[mask].reset_index(drop=True), extra_emb[torch.from_numpy(mask)]
        if extra_df.empty:
            print(f"Extra dataset {name}: every fatwa already loaded or excluded")
            continue
        extra_df["fatwa_id"] = int(df["fatwa_id"].max()) + 1 + np.arange(len(extra_df))
        df = pd.concat([df, extra_df], ignore_index=True)
        embeddings = torch.cat([embeddings, F.normalize(extra_emb, p=2, dim=1)], dim=0).contiguous()
        extra_sources += [s for s in extra_df["source"].dropna().unique() if s not in extra_sources]
        print(f"Added extra dataset {name}: {len(extra_df):,} fatwas ({extra_df['source'].iloc[0]})")
    return df, embeddings, extra_sources


@dataclass
class Corpus:
    """Row i of `df` belongs to row i of `embeddings`."""
    df: pd.DataFrame
    embeddings: torch.Tensor

    @property
    def scholars(self) -> list[str]:
        return sorted(self.df["source"].dropna().unique().tolist())

    def only(self, keep: np.ndarray) -> Corpus:
        """The rows where `keep` is true, with their embeddings."""
        if keep.all():
            return self
        return Corpus(self.df.loc[keep].reset_index(drop=True), self.embeddings[torch.as_tensor(keep.copy())].contiguous())


def load_corpus(data_dir: Path) -> Corpus:
    """The multi-scholar corpus (or the older Bin Baz one if only that is on disk) plus every extra dataset."""
    multi_csv = data_dir / "multi_scholar_clean.csv"
    if not multi_csv.exists() and (data_dir / "cleaned" / "multi_scholar_clean.csv").exists():
        multi_csv = data_dir / "cleaned" / "multi_scholar_clean.csv"

    multi_emb = data_dir / "qwen3_06b_multi_scholar_embeddings.pt"
    if not multi_emb.exists() and (data_dir / "cleaned" / "qwen3_06b_multi_scholar_embeddings.pt").exists():
        multi_emb = data_dir / "cleaned" / "qwen3_06b_multi_scholar_embeddings.pt"

    binbaz_csv = data_dir / "binbaz_clean.csv"
    binbaz_emb = data_dir / "qwen3_06b_title_answer_embeddings.pt"

    if multi_csv.exists() and multi_emb.exists():
        clean_csv = multi_csv
        embeddings_pt = multi_emb
        print(f"Loading Multi-Scholar corpus from {clean_csv} and embeddings from {embeddings_pt}...")
    elif binbaz_csv.exists() and binbaz_emb.exists():
        clean_csv = binbaz_csv
        embeddings_pt = binbaz_emb
        print(f"Loading Bin Baz corpus from {clean_csv} and embeddings from {embeddings_pt}...")
    else:
        missing = [p for p in (multi_csv, multi_emb) if not p.exists()]
        raise FileNotFoundError(
            f"Missing required data assets in {data_dir}. Missing:\n" + "\n".join(f"- {p}" for p in missing)
        )

    df = pd.read_csv(clean_csv)
    embeddings = torch.load(embeddings_pt, map_location="cpu", weights_only=True)
    if isinstance(embeddings, dict):
        for key in ("embeddings", "tensor", "data"):
            if key in embeddings:
                embeddings = embeddings[key]
                break
    if not torch.is_tensor(embeddings):
        embeddings = torch.as_tensor(embeddings)

    embeddings = embeddings.float().contiguous()
    if embeddings.ndim != 2:
        raise ValueError(f"Expected [N, D] embeddings, got shape {tuple(embeddings.shape)}")
    if embeddings.shape[0] != len(df):
        if embeddings.shape[0] < len(df):
            print(f"Notice: embeddings count ({embeddings.shape[0]:,}) < CSV rows ({len(df):,}). Slicing DataFrame.")
            df = df.iloc[: embeddings.shape[0]].copy()
        else:
            raise ValueError(f"Embedding row count {embeddings.shape[0]} != CSV row count {len(df)}")
    if embeddings.shape[1] != 1024:
        raise ValueError(f"Expected embedding dimension 1024, got {embeddings.shape[1]}")

    embeddings = F.normalize(embeddings, p=2, dim=1)
    df, embeddings, extra_sources = append_extra_datasets(data_dir, df, embeddings)

    required_cols = {"fatwa_id", "source", "title", "question", "answer"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_cols)}")
    # An empty cell is read as NaN, which would be shown to the user (and sent to the judge) as the word "nan".
    df[["title", "question", "answer"]] = df[["title", "question", "answer"]].fillna("").astype(str)

    for column in ("categories", "links"):
        if column not in df.columns:
            df[column] = ""
    if "embed_text" not in df.columns:
        df["embed_text"] = df["title"] + " — " + df["answer"]
    corpus = Corpus(df, embeddings)

    searched = INCLUDED_SCHOLARS + [s for s in extra_sources if s not in INCLUDED_SCHOLARS]
    keep = df["source"].isin(searched).to_numpy()
    if keep.any():
        corpus = corpus.only(keep)
        print(f"Searching {searched}: {len(corpus.df):,} of {len(df):,} fatwas.")
    else:
        print(f"Warning: none of {searched} found in corpus sources {corpus.scholars}; keeping all rows.")

    has_answer = (corpus.df["answer"].str.strip() != "").to_numpy()  # without one there is nothing to show or judge
    if not has_answer.all():
        corpus = corpus.only(has_answer)
        print(f"Left out {int((~has_answer).sum())} fatwas without an answer text.")

    corpus.df["categories_list"] = corpus.df["categories"].apply(parse_categories)
    return corpus


def download_corpus(data_dir: Path) -> None:
    """Fetch the corpus and its embeddings from Hugging Face unless they are already on disk."""
    from huggingface_hub import hf_hub_download

    data_dir.mkdir(parents=True, exist_ok=True)

    # Check if multi-scholar assets are already in place
    has_multi = (data_dir / "multi_scholar_clean.csv").exists() and (
        data_dir / "qwen3_06b_multi_scholar_embeddings.pt"
    ).exists()
    if has_multi:
        return

    # Check if Bin Baz assets are already in place
    has_binbaz = (data_dir / "binbaz_clean.csv").exists() and (
        data_dir / "qwen3_06b_title_answer_embeddings.pt"
    ).exists()

    # Try downloading multi-scholar files from DATA_REPO_ID first
    print(f"Checking for multi-scholar assets in Hugging Face dataset '{DATA_REPO_ID}'...")
    multi_success = True
    for name in MULTI_SCHOLAR_DATA_FILES:
        target = data_dir / name
        if target.exists():
            continue
        try:
            print(f"Downloading {name} from {DATA_REPO_ID} ...")
            hf_hub_download(repo_id=DATA_REPO_ID, repo_type="dataset", filename=name, local_dir=data_dir)
        except Exception as e:
            print(f"Notice: Could not download {name} from {DATA_REPO_ID} ({type(e).__name__}).")
            multi_success = False
            break

    if multi_success and (data_dir / "multi_scholar_clean.csv").exists():
        print("Successfully fetched multi-scholar assets from Hugging Face.")
        return

    # If multi-scholar files were not found on HF repo and not already on disk, fall back to Bin Baz
    if not has_binbaz:
        print(f"Falling back to Bin Baz base dataset in '{DATA_REPO_ID}'...")
        for name in BINBAZ_DATA_FILES:
            if (data_dir / name).exists():
                continue
            try:
                print(f"Downloading {name} from {DATA_REPO_ID} ...")
                hf_hub_download(repo_id=DATA_REPO_ID, repo_type="dataset", filename=name, local_dir=data_dir)
            except Exception as e:
                print(f"Warning: Failed to download {name}: {e}")
