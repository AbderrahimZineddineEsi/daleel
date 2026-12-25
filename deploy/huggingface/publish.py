"""Uploads the demo to its Hugging Face Space: HF_TOKEN=... python deploy/huggingface/publish.py"""
import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SPACE = os.environ.get("DALEEL_SPACE", "ZenoAbderrahim/daleel")

files = {name: HERE / name for name in ("app.py", "README.md", "requirements.txt")}
files["LICENSE"] = ROOT / "LICENSE"
files |= {p.relative_to(ROOT).as_posix(): p for p in (ROOT / "daleel").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
HfApi().create_commit(
    SPACE, repo_type="space", commit_message="Update the demo",
    operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=path) for name, path in files.items()],
)
print(f"Uploaded {len(files)} files to https://huggingface.co/spaces/{SPACE}")
