"""Generate the reusable 4-commit Kaggle notebook for Daleel Laya v2 experiments (M1..M8)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
NB_PATH = OUT_DIR / "daleel_laya_v2_kaggle.ipynb"


def md_cell(text: str, cid: str):
    return {
        "cell_type": "markdown",
        "id": cid,
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str, cid: str):
    return {
        "cell_type": "code",
        "id": cid,
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


CELL_0_MD = r"""
# Daleel Laya v2 — 8-Experiment Fine-Tuning Notebook (4 Safe Pair Commits)

Trains `M1`–`M8` in **4 safe pair commits** on Kaggle (**GPU T4 × 2**) and **automatically uploads every finished model, training curve, validation predictions, and quick-eval metrics to one organized Hugging Face repo** (`<username>/daleel-laya-v2-experiments`).

### Quick Start (change ONLY `COMMIT_PAIR` in Cell 1)
1. Upload the updated `daleel_laya_v2_bundle.zip` (`v2_clean_3teacher`, with MiniMax-repaired 7k + clean 3-teacher 20k) as a Kaggle Dataset version and attach it under **Input**.
2. Right sidebar → **Settings**: Accelerator **`GPU T4 x2`**, Internet **`ON`**, Add-ons → Secrets → **`HF_TOKEN`** (write token).
3. In **Cell 1**, pick the pair for this commit and click **Save Version → Save & Run All** (up to 2 commits can run in parallel):
   - **Commit 1** *(done)*: `COMMIT_PAIR = "pair1"` → `M1_cont_ds_bal` + `M2_cont_ds_unbal` (~45–70 min)
   - **Commit 2** *(done)*: `COMMIT_PAIR = "pair2"` → `M3_base_ds_bal` + `M4_base_ds_unbal` (~60–95 min)
   - **Commit 3**: `COMMIT_PAIR = "pair3"` → `M5_base_full_bal` + `M6_base_full_unbal` (Clean 3-Teacher 20k, ~1.5–2.2 hr)
   - **Commit 4**: `COMMIT_PAIR = "pair4"` → `M7_base_mm_bal` + `M8_base_mm_unbal` (MiniMax-Only 7k from base, ~35–55 min)

### Hugging Face Organization (`<username>/daleel-laya-v2-experiments`)
```text
├── README.md                  # Auto-updated live leaderboard across all commits
├── results_index.json         # Machine-readable metrics for all completed runs
├── data_manifest.json         # Exact dataset counts, splits & SHA-256 checksums
└── runs/
    ├── M1_cont_ds_bal/        # Full loadable Laya checkpoint + logs + evals
    ├── M2_cont_ds_unbal/
    ├── M3_base_ds_bal/
    ├── M4_base_ds_unbal/
    ├── M5_base_full_bal/
    ├── M6_base_full_unbal/
    ├── M7_base_mm_bal/
    └── M8_base_mm_unbal/
```
"""

CELL_1_CFG = r'''
# ==============================================================================
# 1. EXPERIMENT SELECTION & HUGGING FACE CONFIG  (EDIT ONLY `COMMIT_PAIR`!)
# ==============================================================================
COMMIT_PAIR = "pair3"   # <-- "pair1" (M1+M2) | "pair2" (M3+M4) | "pair3" (M5+M6) | "pair4" (M7+M8)
CUSTOM_RUNS = None      # Optional override, e.g. ["M7_base_mm_bal"]

HF_REPO_SHORT = "daleel-laya-v2-experiments"
HF_PRIVATE = True                  # Keep experiments private until you pick the winner
SKIP_IF_ON_HF = True               # Auto-resume: skip a run if runs/<id>/run_summary.json exists on HF
CLEAN_WEIGHTS_AFTER_UPLOAD = True  # Keep Kaggle disk usage tiny after confirmed HF upload

BASE_MODEL = "convaiinnovations/laya-multilingual"
CURRENT_MODEL = "ZenoAbderrahim/laya-multilingual-fatwa-relevance"

EXPERIMENTS = {
    "M1_cont_ds_bal": {
        "desc": "Current M0 + DeepSeek 10k Balanced (continual FT, gentle LR)",
        "start_model": CURRENT_MODEL,
        "train": "ds_bal_train.jsonl",
        "val": "ds_bal_val.jsonl",
        "epochs": 3,
        "lr_encoder": 5.0e-6,
        "lr_head": 3.0e-5,
        "pick_best": True,
    },
    "M2_cont_ds_unbal": {
        "desc": "Current M0 + DeepSeek 10k Unbalanced (continual FT, gentle LR)",
        "start_model": CURRENT_MODEL,
        "train": "ds_unbal_train.jsonl",
        "val": "ds_unbal_val.jsonl",
        "epochs": 3,
        "lr_encoder": 5.0e-6,
        "lr_head": 3.0e-5,
        "pick_best": True,
    },
    "M3_base_ds_bal": {
        "desc": "Base Laya + DeepSeek 10k Balanced",
        "start_model": BASE_MODEL,
        "train": "ds_bal_train.jsonl",
        "val": "ds_bal_val.jsonl",
        "epochs": 4,
        "lr_encoder": 2.0e-5,
        "lr_head": 1.0e-4,
        "pick_best": True,
    },
    "M4_base_ds_unbal": {
        "desc": "Base Laya + DeepSeek 10k Unbalanced",
        "start_model": BASE_MODEL,
        "train": "ds_unbal_train.jsonl",
        "val": "ds_unbal_val.jsonl",
        "epochs": 4,
        "lr_encoder": 2.0e-5,
        "lr_head": 1.0e-4,
        "pick_best": True,
    },
    "M5_base_full_bal": {
        "desc": "Base Laya + Clean 3-Teacher 20k (GPT-clean + MiniMax-7k + DeepSeek-10k) Balanced",
        "start_model": BASE_MODEL,
        "train": "full_bal_train.jsonl",
        "val": "full_bal_val.jsonl",
        "epochs": 3,
        "lr_encoder": 1.5e-5,
        "lr_head": 8.0e-5,
        "pick_best": True,
    },
    "M6_base_full_unbal": {
        "desc": "Base Laya + Clean 3-Teacher 20k (GPT-clean + MiniMax-7k + DeepSeek-10k) Unbalanced",
        "start_model": BASE_MODEL,
        "train": "full_unbal_train.jsonl",
        "val": "full_unbal_val.jsonl",
        "epochs": 3,
        "lr_encoder": 1.5e-5,
        "lr_head": 8.0e-5,
        "pick_best": True,
    },
    "M7_base_mm_bal": {
        "desc": "Base Laya + MiniMax-M3.1 7k (repaired written) Balanced",
        "start_model": BASE_MODEL,
        "train": "mm_bal_train.jsonl",
        "val": "mm_bal_val.jsonl",
        "epochs": 3,
        "lr_encoder": 1.5e-5,
        "lr_head": 8.0e-5,
        "pick_best": True,
    },
    "M8_base_mm_unbal": {
        "desc": "Base Laya + MiniMax-M3.1 7k (repaired written) Unbalanced",
        "start_model": BASE_MODEL,
        "train": "mm_unbal_train.jsonl",
        "val": "mm_unbal_val.jsonl",
        "epochs": 3,
        "lr_encoder": 1.5e-5,
        "lr_head": 8.0e-5,
        "pick_best": True,
    },
}

PAIRS = {
    "pair1": ["M1_cont_ds_bal", "M2_cont_ds_unbal"],
    "pair2": ["M3_base_ds_bal", "M4_base_ds_unbal"],
    "pair3": ["M5_base_full_bal", "M6_base_full_unbal"],
    "pair4": ["M7_base_mm_bal", "M8_base_mm_unbal"],
}

SELECTED_RUNS = CUSTOM_RUNS if CUSTOM_RUNS else PAIRS[COMMIT_PAIR]
print(f"Commit pair : {COMMIT_PAIR}")
print(f"Runs queued : {SELECTED_RUNS}")
for rid in SELECTED_RUNS:
    e = EXPERIMENTS[rid]
    print(f"  - {rid}: {e['desc']} | start={e['start_model']} | ep={e['epochs']} | lr={e['lr_encoder']}/{e['lr_head']}")
'''

CELL_2_ENV = r'''
# ==============================================================================
# 2. ENVIRONMENT, GPU CHECK & DEPENDENCIES
# ==============================================================================
import subprocess, sys

subprocess.run(["nvidia-smi"], check=False)
subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "laya>=0.1.6", "transformers>=4.48.0", "safetensors",
        "huggingface_hub>=0.25.0", "accelerate", "scikit-learn", "tabulate",
    ],
    check=True,
)

import os, torch, laya, transformers
print(f"PyTorch      : {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPUs: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}      : {p.name} ({p.total_memory / (1024**3):.1f} GB)")
print(f"Laya         : {laya.__version__} | Transformers: {transformers.__version__}")
'''

CELL_3_DATA_HF = r'''
# ==============================================================================
# 3. AUTHENTICATE HUGGING FACE & LOCATE FROZEN DATASET BUNDLE
# ==============================================================================
import json, os, shutil, zipfile
from pathlib import Path
from huggingface_hub import HfApi

HF_TOKEN = None
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    if HF_TOKEN:
        print("Loaded HF_TOKEN from Kaggle Secrets.")
except Exception:
    pass
if not HF_TOKEN:
    HF_TOKEN = os.getenv("HF_TOKEN")
assert HF_TOKEN and HF_TOKEN.startswith("hf_"), (
    "HF_TOKEN secret is required! Add your Hugging Face write token under Kaggle Add-ons -> Secrets -> HF_TOKEN."
)
os.environ["HF_TOKEN"] = HF_TOKEN

hf_api = HfApi(token=HF_TOKEN)
HF_USER = hf_api.whoami()["name"]
HF_REPO_ID = f"{HF_USER}/{HF_REPO_SHORT}"
hf_api.create_repo(HF_REPO_ID, repo_type="model", private=HF_PRIVATE, exist_ok=True)
print(f"HF ready     : https://huggingface.co/{HF_REPO_ID} (private={HF_PRIVATE})")

# Locate bundle ZIP or already-extracted bundle folder
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./work_daleel_v2")
DATA_DIR = WORK_DIR / "bundle_data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

bundle_zip = None
extracted_dir = None
search_roots = [Path("/kaggle/input"), WORK_DIR, Path(".")]
for root in search_roots:
    if not root.exists():
        continue
    for p in root.rglob("*"):
        if p.name == "daleel_laya_v2_bundle.zip" and p.is_file():
            bundle_zip = p
            break
        if p.name == "data_manifest.json" and (p.parent / "ds_bal_train.jsonl").exists():
            extracted_dir = p.parent
            break
    if bundle_zip or extracted_dir:
        break

if extracted_dir is not None:
    DATA_DIR = extracted_dir
    print(f"Using extracted bundle dir: {DATA_DIR}")
elif bundle_zip is not None:
    print(f"Extracting {bundle_zip} -> {DATA_DIR}")
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        zf.extractall(DATA_DIR)
else:
    raise FileNotFoundError(
        "Could not find daleel_laya_v2_bundle.zip (or extracted JSONLs) under /kaggle/input or /kaggle/working! "
        "Upload daleel_laya_v2_bundle.zip as a Kaggle Dataset and attach it under Input."
    )

manifest = json.loads((DATA_DIR / "data_manifest.json").read_text(encoding="utf-8"))
bundle_ver = manifest.get("version", "v1_legacy")
print(f"\nBundle manifest (version={bundle_ver}):")
for k, v in manifest["files"].items():
    print(f"  {k:18s}: {v['rows']:5d} rows | {v['questions']:4d} qs | pos={v['pos']:4d} ({v['pos_pct']:4.1f}%) | yt={v['youtube_rows']:4d}")

# Guard against accidentally running Pair 3 / Pair 4 on the old v1 bundle!
needs_v2 = any(rid in ("M5_base_full_bal", "M6_base_full_unbal", "M7_base_mm_bal", "M8_base_mm_unbal") for rid in SELECTED_RUNS)
if needs_v2 and (bundle_ver != "v2_clean_3teacher" or not (DATA_DIR / "mm_bal_train.jsonl").exists()):
    raise RuntimeError(
        "Attached bundle is the OLD v1 dataset! Upload the updated daleel_laya_v2_bundle.zip "
        "(version='v2_clean_3teacher' with MiniMax-repaired 7k + clean 3-teacher 20k) as a new Kaggle Dataset version first."
    )

# Upload data_manifest.json to HF repo root for provenance (retry-safe for parallel commits)
import time as _time
for _att in range(3):
    try:
        hf_api.upload_file(
            path_or_fileobj=str(DATA_DIR / "data_manifest.json"),
            path_in_repo="data_manifest.json",
            repo_id=HF_REPO_ID,
            repo_type="model",
            commit_message=f"Sync frozen data_manifest.json ({bundle_ver})",
        )
        print("Synced data_manifest.json to HF.")
        break
    except Exception as _e:
        print(f"[manifest sync retry {_att+1}/3]: {_e}")
        _time.sleep(2 * (_att + 1))
'''

TRAIN_DDP_CODE = r'''"""DDP trainer for Daleel Laya v2 experiments (2xT4 Kaggle or single GPU/CPU).

Features:
- Canonical Laya RLCD objective + post-training temperature calibration on held-out questions.
- Per-epoch held-out validation metrics (loss, accuracy, pos recall/precision, neg specificity,
  macro F1, ROC-AUC, ECE, written vs YouTube breakdown).
- Optional best-epoch selection (`--pick-best`) stored in CPU RAM (zero extra disk bloat)
  so continual FT / multi-epoch runs never save an overfitted final epoch.
- Safe DDP sharding (deterministic shuffle + trim to world_size multiple).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from sklearn.metrics import f1_score, roc_auc_score
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer

from laya.calibrate import fit_temperature_map
from laya.common import build_model, collate_items
from laya.train import (
    calibration_records,
    calibration_report,
    encode_item,
    evaluate_records,
    items_from_rows,
    read_jsonl,
    rlcd_loss,
    save_checkpoint,
    sigma_at,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("output_dir")
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--lr-encoder", type=float, default=2.0e-5)
    p.add_argument("--lr-head", type=float, default=1.0e-4)
    p.add_argument("--sigma-start", type=float, default=0.4)
    p.add_argument("--sigma-end", type=float, default=0.1)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--head-max-len", type=int, default=256)
    p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--pick-best", action="store_true")
    p.add_argument("--cfg-extra", default="{}")
    return p.parse_args()


def binary_metrics_from_records(records, val_meta):
    """Compute full per-class binary metrics (TP/TN/FP/FN, recall, spec, macro F1, ROC-AUC)."""
    # Option order in LAYA_QUESTION_SCHEMA: 0 = 'answers-it', 1 = 'does-not-answer'
    y_true, y_pred, y_prob = [], [], []
    yt_flags = []
    for rec, meta in zip(records, val_meta):
        _, logits, target, k = rec
        # Softmax probability of option 0 ('answers-it')
        l0, l1 = float(logits[0]), float(logits[1])
        m = max(l0, l1)
        e0, e1 = math.exp(l0 - m), math.exp(l1 - m)
        p_pos = e0 / (e0 + e1)
        g = 1 if float(target[0]) >= float(target[1]) else 0
        p = 1 if p_pos >= 0.5 else 0
        y_true.append(g)
        y_pred.append(p)
        y_prob.append(p_pos)
        yt_flags.append(bool(meta.get("is_youtube", False)))

    def _calc(mask):
        yt = [a for a, m in zip(y_true, mask) if m]
        yp = [a for a, m in zip(y_pred, mask) if m]
        pr = [a for a, m in zip(y_prob, mask) if m]
        if not yt:
            return None
        tp = sum(a == 1 and b == 1 for a, b in zip(yt, yp))
        tn = sum(a == 0 and b == 0 for a, b in zip(yt, yp))
        fp = sum(a == 0 and b == 1 for a, b in zip(yt, yp))
        fn = sum(a == 1 and b == 0 for a, b in zip(yt, yp))
        n = len(yt)
        acc = (tp + tn) / max(1, n)
        pos_rec = tp / max(1, tp + fn)
        pos_prec = tp / max(1, tp + fp)
        neg_spec = tn / max(1, tn + fp)
        mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        auc = float(roc_auc_score(yt, pr)) if len(set(yt)) == 2 else None
        return {
            "n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": round(acc, 4),
            "pos_recall": round(pos_rec, 4),
            "pos_precision": round(pos_prec, 4),
            "neg_specificity": round(neg_spec, 4),
            "macro_f1": round(mf1, 4),
            "roc_auc": round(auc, 4) if auc is not None else None,
        }

    all_m = _calc([True] * len(y_true))
    base_ev = evaluate_records(records)
    out = {
        **all_m,
        "loss": round(float(base_ev["loss"]), 4),
        "ece": round(float(base_ev["ece"]), 4),
    }
    wr_m = _calc([not f for f in yt_flags])
    yt_m = _calc(yt_flags)
    if wr_m:
        out["written"] = wr_m
    if yt_m:
        out["youtube"] = yt_m
    return out


def main():
    args = parse_args()
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.model_dir, "rl_agent_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["gradient_checkpointing"] = True
    cfg["max_tokens_per_batch"] = 4096
    cfg["max_len"] = args.max_len
    cfg["head_max_len"] = args.head_max_len
    max_len = cfg["max_len"]
    head_max_len = cfg["head_max_len"]

    tok = AutoTokenizer.from_pretrained(os.path.join(args.model_dir, "tokenizer"))
    model = build_model(cfg, encoder_dir=os.path.join(args.model_dir, "encoder"))
    weights = load_file(os.path.join(args.model_dir, "model.safetensors"))
    model.load_state_dict(weights, strict=True)
    model.float()  # fp32 master weights; autocast handles fp16 forward/backward

    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = True
    model.to(device)
    model.train()

    ddp_model = DDP(model, device_ids=[local_rank] if cuda else None, find_unused_parameters=True)

    train_rows = read_jsonl(args.train)
    val_rows = read_jsonl(args.val)
    train_items, tr_skipped = items_from_rows(tok, train_rows, max_len, head_max_len)
    val_items, va_skipped = items_from_rows(tok, val_rows, max_len, head_max_len)
    # Match metadata aligned to non-skipped val items (one question per row -> 1-to-1 when va_skipped == 0)
    val_meta = [r.get("metadata", {}) for r in val_rows]
    if len(val_meta) != len(val_items):
        val_meta = [{}] * len(val_items)

    # Deterministic shuffle & exact trim to multiple of world_size before sharding (prevents DDP deadlock)
    random.Random(args.seed).shuffle(train_items)
    train_items = train_items[: len(train_items) // world_size * world_size]
    my_items = train_items[rank::world_size]

    enc_params = [p for n, p in ddp_model.named_parameters() if "encoder." in n]
    head_params = [p for n, p in ddp_model.named_parameters() if "encoder." not in n]
    optimizer = torch.optim.AdamW(
        [{"params": enc_params, "lr": args.lr_encoder}, {"params": head_params, "lr": args.lr_head}],
        weight_decay=0.01,
    )
    total_updates = math.ceil(math.ceil(len(my_items) / args.micro_batch) / args.grad_accum) * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_updates), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    history = {
        "name": args.name,
        "args": vars(args),
        "world_size": world_size,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_items": len(train_items),
        "val_items": len(val_items),
        "skipped": {"train": tr_skipped, "val": va_skipped},
        "optimizer_updates": total_updates,
        "epochs": [],
    }
    if rank == 0:
        print(
            f"[{args.name}] train={len(train_items)} ({len(my_items)}/rank) | val={len(val_items)} | "
            f"epochs={args.epochs} | updates={total_updates} | lr={args.lr_encoder:.1e}/{args.lr_head:.1e} | skipped={tr_skipped}/{va_skipped}",
            flush=True,
        )

    def eval_val():
        model.eval()
        recs = calibration_records(model, tok, val_items, device, max_len, head_max_len, batch_size=16)
        model.train()
        return recs, binary_metrics_from_records(recs, val_meta)

    t0 = time.time()
    best_score = (-1.0, -1.0)
    best_epoch = 0
    best_state_cpu = None

    if rank == 0:
        _, vm0 = eval_val()
        history["val_before"] = vm0
        print(
            f"  [before] loss={vm0['loss']:.4f} acc={vm0['accuracy']:.4f} mf1={vm0['macro_f1']:.4f} "
            f"rec={vm0['pos_recall']:.4f} spec={vm0['neg_specificity']:.4f} auc={vm0['roc_auc']}",
            flush=True,
        )
    dist.barrier()

    for epoch in range(args.epochs):
        random.seed(args.seed + epoch + rank)
        random.shuffle(my_items)
        epoch_loss, n_batches = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        accum_step = 0

        sigma = sigma_at(epoch, args.epochs, args.sigma_start, args.sigma_end)
        steps_per_epoch = math.ceil(len(my_items) / args.micro_batch)

        for b_idx in range(0, len(my_items), args.micro_batch):
            chunk = my_items[b_idx : b_idx + args.micro_batch]
            if not chunk:
                continue
            encoded = [encode_item(tok, it, max_len, head_max_len) for it in chunk]
            batch = collate_items([encoded], tok.pad_token_id)

            with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                logits, _ = ddp_model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["marker_pos"].to(device),
                    batch["marker_mask"].to(device),
                    batch["qtype"].to(device),
                )
            logits = logits.float()
            mask = batch["marker_mask"].to(device)
            target = batch["target"].to(device)
            loss = rlcd_loss(
                logits, target, mask, batch["qtype"].to(device), sigma,
                samples=args.group_size, w_sph=0.75, w_rps=1.0,
            )

            window_start = (accum_step // args.grad_accum) * args.grad_accum
            window_size = min(args.grad_accum, steps_per_epoch - window_start)
            scaler.scale(loss / window_size).backward()
            accum_step += 1

            if accum_step % args.grad_accum == 0 or (b_idx + args.micro_batch) >= len(my_items):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            epoch_loss += float(loss.item())
            n_batches += 1
            if rank == 0 and (n_batches % 100) == 0:
                print(
                    f"  Epoch {epoch+1}/{args.epochs} | Step {n_batches}/{steps_per_epoch} | "
                    f"Loss {loss.item():.4f} | LR {scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )

        dist.barrier()
        if rank == 0:
            _, vm = eval_val()
            avg_loss = round(epoch_loss / max(1, n_batches), 4)
            history["epochs"].append({
                "epoch": epoch + 1,
                "train_loss": avg_loss,
                "sigma": round(sigma, 4),
                "elapsed_s": round(time.time() - t0, 1),
                "val": vm,
            })
            yt_str = f" | YT rec={vm['youtube']['pos_recall']:.3f} mf1={vm['youtube']['macro_f1']:.3f}" if "youtube" in vm else ""
            print(
                f"=== Epoch {epoch+1}/{args.epochs} ({time.time()-t0:.0f}s) | tr_loss={avg_loss:.4f} | "
                f"val loss={vm['loss']:.4f} acc={vm['accuracy']:.4f} mf1={vm['macro_f1']:.4f} "
                f"rec={vm['pos_recall']:.4f} spec={vm['neg_specificity']:.4f} auc={vm['roc_auc']}{yt_str} ===",
                flush=True,
            )
            score_key = (vm["macro_f1"], vm["roc_auc"] or 0.0)
            if score_key > best_score:
                best_score = score_key
                best_epoch = epoch + 1
                if args.pick_best:
                    best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        dist.barrier()

    # Finalize on rank 0: optionally restore best epoch, fit temperature calibration, save checkpoint
    if rank == 0:
        del optimizer, scaler, scheduler
        if cuda:
            torch.cuda.empty_cache()

        selected_epoch = args.epochs
        if args.pick_best and best_state_cpu is not None and best_epoch != args.epochs:
            print(f"\nRestoring best validation checkpoint from epoch {best_epoch} (macro_f1={best_score[0]:.4f})...", flush=True)
            model.load_state_dict({k: v.to(device) for k, v in best_state_cpu.items()}, strict=True)
            selected_epoch = best_epoch
        best_state_cpu = None
        history["selected_epoch"] = selected_epoch
        history["best_epoch"] = best_epoch

        print("\nFitting post-training temperature calibration on held-out val...", flush=True)
        model.eval()
        records = calibration_records(model, tok, val_items, device, max_len, head_max_len, batch_size=16)
        try:
            fitted = fit_temperature_map(records)
            fitted_temps = fitted["temperature"]
            history["calibration"] = {
                "temperature": fitted_temps,
                "temperature_by_options": fitted["temperature_by_options"],
                "n_by_bucket": fitted["n_by_bucket"],
                "clamped": fitted.get("temperature_clamped"),
                "report": calibration_report(records, fitted_temps),
                "val_at_t1": evaluate_records(records),
                "val_at_fitted": evaluate_records(records, fitted_temps, fitted["temperature_by_options"]),
            }
            print("Fitted temperatures:", [round(t, 3) for t in fitted_temps], flush=True)
        except Exception as e:
            print("Temperature fitting fallback:", e, flush=True)
            fitted_temps, fitted = None, {"temperature_by_options": {}}

        out_cfg = dict(cfg, max_len=max_len, head_max_len=head_max_len)
        out_cfg["fine_tuned"] = True
        out_cfg["model_name"] = args.name
        out_cfg.update(json.loads(args.cfg_extra))
        if fitted_temps is not None:
            out_cfg["temperature"] = fitted_temps
            out_cfg.pop("temperature_by_options", None)
            if fitted["temperature_by_options"]:
                out_cfg["temperature_by_options"] = fitted["temperature_by_options"]

        save_checkpoint(model, tok, out_cfg, args.output_dir)
        history["total_seconds"] = round(time.time() - t0, 1)
        Path(args.output_dir, "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"Saved calibrated checkpoint + train_log.json -> {args.output_dir} ({history['total_seconds']}s)", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
'''

CELL_4_WRITE_DDP = f"""# ==============================================================================
# 4. WRITE DDP TRAINING SCRIPT (/kaggle/working/train_ddp.py)
# ==============================================================================
from pathlib import Path

TRAIN_SCRIPT = WORK_DIR / "train_ddp.py"
TRAIN_SCRIPT.write_text({TRAIN_DDP_CODE!r}, encoding="utf-8")
print(f"Wrote {{TRAIN_SCRIPT}} ({{TRAIN_SCRIPT.stat().st_size:,}} bytes)")
"""

CELL_5_HELPERS = r'''
# ==============================================================================
# 5. EVALUATION & ORGANIZED HUGGING FACE UPLOAD HELPERS
# ==============================================================================
import gc, time
import numpy as np
import pandas as pd
import torch
import laya
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from huggingface_hub import hf_hub_download, snapshot_download
from laya.agent import _fix_tokenizer_config


def sweep_best_threshold(rows_pred):
    """Find the probability cutoff maximizing Macro F1 on `rows_pred` (diagnostic / val-tuning)."""
    y_true = [1 if r["gold"] == "answers-it" else 0 for r in rows_pred]
    y_prob = [float(r["p_pos"]) for r in rows_pred]
    best = None
    for step in range(10, 91, 2):
        thr = step / 100.0
        yp = [1 if p >= thr else 0 for p in y_prob]
        tp = sum(a == 1 and b == 1 for a, b in zip(y_true, yp))
        tn = sum(a == 0 and b == 0 for a, b in zip(y_true, yp))
        fp = sum(a == 0 and b == 1 for a, b in zip(y_true, yp))
        fn = sum(a == 1 and b == 0 for a, b in zip(y_true, yp))
        mf1 = float(f1_score(y_true, yp, average="macro", zero_division=0))
        acc = (tp + tn) / max(1, len(y_true))
        rec = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        cand = {
            "threshold": round(thr, 2),
            "accuracy": round(acc, 4),
            "macro_f1": round(mf1, 4),
            "pos_recall": round(rec, 4),
            "neg_specificity": round(spec, 4),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        }
        if best is None or (cand["macro_f1"], cand["accuracy"]) > (best["macro_f1"], best["accuracy"]):
            best = cand
    return best


def eval_at_threshold(rows_pred, thr: float):
    y_true = [1 if r["gold"] == "answers-it" else 0 for r in rows_pred]
    yp = [1 if float(r["p_pos"]) >= thr else 0 for r in rows_pred]
    tp = sum(a == 1 and b == 1 for a, b in zip(y_true, yp))
    tn = sum(a == 0 and b == 0 for a, b in zip(y_true, yp))
    fp = sum(a == 0 and b == 1 for a, b in zip(y_true, yp))
    fn = sum(a == 1 and b == 0 for a, b in zip(y_true, yp))
    return {
        "threshold": round(float(thr), 2),
        "accuracy": round((tp + tn) / max(1, len(y_true)), 4),
        "macro_f1": round(float(f1_score(y_true, yp, average="macro", zero_division=0)), 4),
        "pos_recall": round(tp / max(1, tp + fn), 4),
        "neg_specificity": round(tn / max(1, tn + fp), 4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def compute_slice_metrics(rows_pred):
    y_true = [1 if r["gold"] == "answers-it" else 0 for r in rows_pred]
    y_pred = [1 if r["pred"] == "answers-it" else 0 for r in rows_pred]
    y_prob = [float(r["p_pos"]) for r in rows_pred]

    def _sub(mask):
        yt = [a for a, m in zip(y_true, mask) if m]
        yp = [a for a, m in zip(y_pred, mask) if m]
        pr = [a for a, m in zip(y_prob, mask) if m]
        if not yt:
            return None
        tp = sum(a == 1 and b == 1 for a, b in zip(yt, yp))
        tn = sum(a == 0 and b == 0 for a, b in zip(yt, yp))
        fp = sum(a == 0 and b == 1 for a, b in zip(yt, yp))
        fn = sum(a == 1 and b == 0 for a, b in zip(yt, yp))
        n = len(yt)
        acc = (tp + tn) / max(1, n)
        pos_rec = tp / max(1, tp + fn)
        pos_prec = tp / max(1, tp + fp)
        pos_f1 = 2 * pos_rec * pos_prec / max(1e-9, pos_rec + pos_prec)
        neg_spec = tn / max(1, tn + fp)
        neg_npv = tn / max(1, tn + fn)
        neg_f1 = 2 * neg_spec * neg_npv / max(1e-9, neg_spec + neg_npv)
        mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        auc = float(roc_auc_score(yt, pr)) if len(set(yt)) == 2 else None
        ap = float(average_precision_score(yt, pr)) if len(set(yt)) == 2 else None
        brier = float(brier_score_loss(yt, pr))
        return {
            "n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": round(acc, 4),
            "macro_f1": round(mf1, 4),
            "pos_recall": round(pos_rec, 4),
            "pos_precision": round(pos_prec, 4),
            "pos_f1": round(pos_f1, 4),
            "neg_specificity": round(neg_spec, 4),
            "neg_npv": round(neg_npv, 4),
            "neg_f1": round(neg_f1, 4),
            "roc_auc": round(auc, 4) if auc is not None else None,
            "pr_auc": round(ap, 4) if ap is not None else None,
            "brier": round(brier, 4),
        }

    out = _sub([True] * len(rows_pred))
    out["median_ms"] = round(float(np.median([r["latency_ms"] for r in rows_pred])), 2)
    out["best_threshold"] = sweep_best_threshold(rows_pred)

    # Written vs YouTube
    if any(r.get("is_youtube") for r in rows_pred):
        out["written"] = _sub([not r.get("is_youtube") for r in rows_pred])
        out["youtube"] = _sub([bool(r.get("is_youtube")) for r in rows_pred])

    # Per scholar
    scholars = sorted({r["scholar"] for r in rows_pred})
    out["by_scholar"] = {s: _sub([r["scholar"] == s for r in rows_pred]) for s in scholars}

    # 3-class breakdown (for eval_100: answers-it / related-only / unrelated)
    g3s = {r.get("gold_3class", "") for r in rows_pred if r.get("gold_3class")}
    if g3s:
        out["by_gold_3class"] = {
            c: {
                "n": sum(r.get("gold_3class") == c for r in rows_pred),
                "ok": sum(r.get("gold_3class") == c and r["pred"] == r["gold"] for r in rows_pred),
            }
            for c in sorted(g3s)
        }
    return out


def evaluate_checkpoint(model_dir: Path, jsonl_path: Path, out_pred_path: Path):
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = laya.Agent(str(model_dir), device=device)

    preds = []
    for r in rows:
        t0 = time.perf_counter()
        res = agent.predict(r["state"], r["questions"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ans = res.get("answers", {}).get("relevance", {})
        probs = ans.get("probabilities") or {}
        p_pos = float(probs.get("answers-it", 1.0 if ans.get("choice") == "answers-it" else 0.0))
        meta = r.get("metadata") or {}
        preds.append({
            "id": meta.get("id"),
            "question_id": meta.get("question_id"),
            "scholar": meta.get("scholar", r["state"].get("scholar", "")),
            "is_youtube": bool(meta.get("is_youtube", False)),
            "gold": r["expected"]["relevance"],
            "gold_3class": meta.get("gold_3class", ""),
            "pred": ans.get("choice", "does-not-answer"),
            "p_pos": round(p_pos, 5),
            "confidence": round(float(ans.get("confidence", max(p_pos, 1.0 - p_pos))), 5),
            "latency_ms": round(dt_ms, 2),
        })

    del agent
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    with out_pred_path.open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return compute_slice_metrics(preds)


def run_exists_on_hf(run_id: str) -> bool:
    try:
        files = set(hf_api.list_repo_files(HF_REPO_ID, repo_type="model"))
        return f"runs/{run_id}/run_summary.json" in files
    except Exception:
        return False


def update_hf_leaderboard(run_summary: dict):
    """Merge this run into results_index.json & README.md at HF repo root (retry-safe for parallel commits)."""
    idx_path = WORK_DIR / "results_index.json"
    readme_path = WORK_DIR / "HF_README.md"
    for attempt in range(3):
        index = {}
        try:
            dl = hf_hub_download(HF_REPO_ID, "results_index.json", repo_type="model", token=HF_TOKEN, force_download=True)
            index = json.loads(Path(dl).read_text(encoding="utf-8"))
        except Exception:
            pass
        index[run_summary["run_id"]] = run_summary
        idx_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")

        lines = [
            "---",
            "license: apache-2.0",
            "tags:",
            "- laya",
            "- daleel",
            "- islamic-fatwa",
            "- experiments",
            "---",
            "",
            "# Daleel Laya v2 — Experiment Hub (`M1`–`M8`)",
            "",
            "Each model checkpoint, training curve (`train_log.json`), predictions, and metrics live under `runs/<run_id>/`.",
            "",
            "## Live Quick-Eval Summary (Val + Unseen `eval_100`)",
            "",
            "| Run | Start | Train rows | Val Acc | Val Macro F1 | Val Pos Rec | Val Neg Spec | Val AUC | Val YT Rec | `eval_100` Acc | `eval_100` Macro F1 | `eval_100` Pos Rec | `eval_100` AUC | Time |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for rid in sorted(index):
            s = index[rid]
            vm = s["val_eval"]
            em = s["eval_100"]
            yt_r = f"{vm['youtube']['pos_recall']*100:.1f}%" if vm.get("youtube") else "—"
            v_auc = f"{vm['roc_auc']:.3f}" if vm.get("roc_auc") is not None else "—"
            e_auc = f"{em['roc_auc']:.3f}" if em.get("roc_auc") is not None else "—"
            start_short = "M0 (curr)" if "fatwa-relevance" in s["config"]["start_model"] else "base"
            lines.append(
                f"| `{rid}` | {start_short} | {s['train_rows']:,} | "
                f"{vm['accuracy']*100:.1f}% | {vm['macro_f1']:.3f} | {vm['pos_recall']*100:.1f}% | {vm['neg_specificity']*100:.1f}% | {v_auc} | {yt_r} | "
                f"{em['accuracy']*100:.1f}% | {em['macro_f1']:.3f} | {em['pos_recall']*100:.1f}% | {e_auc} | {s['train_min']:.1f}m |"
            )
        lines += [
            "",
            "## Loading a Specific Run",
            "```python",
            "from huggingface_hub import snapshot_download",
            "import laya",
            f'local_root = snapshot_download("{HF_REPO_ID}", allow_patterns="runs/M5_base_full_bal/*")',
            'agent = laya.Agent(f"{local_root}/runs/M5_base_full_bal", device="cuda")',
            "```",
        ]
        readme_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        try:
            hf_api.upload_file(
                path_or_fileobj=str(idx_path),
                path_in_repo="results_index.json",
                repo_id=HF_REPO_ID,
                repo_type="model",
                commit_message=f"Update results_index.json with {run_summary['run_id']}",
            )
            hf_api.upload_file(
                path_or_fileobj=str(readme_path),
                path_in_repo="README.md",
                repo_id=HF_REPO_ID,
                repo_type="model",
                commit_message=f"Update leaderboard README with {run_summary['run_id']}",
            )
            return
        except Exception as e:
            print(f"[HF leaderboard retry {attempt+1}/3]: {e}")
            time.sleep(3 * (attempt + 1))


MODEL_CACHE = {}

def get_start_model_dir(model_id: str) -> str:
    if model_id not in MODEL_CACHE:
        print(f"Downloading start model snapshot: {model_id} ...")
        mdir = snapshot_download(model_id, token=HF_TOKEN)
        _fix_tokenizer_config(mdir)
        MODEL_CACHE[model_id] = mdir
    return MODEL_CACHE[model_id]
'''

CELL_6_RUNNER = r'''
# ==============================================================================
# 6. EXECUTE SELECTED PAIR (TRAIN -> EVAL -> UPLOAD TO HF -> CLEANUP)
# ==============================================================================
import shutil, subprocess, sys

RUNS_ROOT = WORK_DIR / "runs"
RUNS_ROOT.mkdir(parents=True, exist_ok=True)
N_GPUS = max(1, torch.cuda.device_count())
completed_summaries = []

for run_id in SELECTED_RUNS:
    cfg = EXPERIMENTS[run_id]
    print("\n" + "=" * 90)
    print(f"RUN: {run_id} — {cfg['desc']}")
    print("=" * 90)

    if SKIP_IF_ON_HF and run_exists_on_hf(run_id):
        print(f"[SKIP] {run_id} already exists on HF ({HF_REPO_ID}/runs/{run_id}). Set SKIP_IF_ON_HF=False to force re-run.")
        continue

    start_dir = get_start_model_dir(cfg["start_model"])
    run_dir = RUNS_ROOT / run_id
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_path = DATA_DIR / cfg["train"]
    val_path = DATA_DIR / cfg["val"]
    eval100_path = DATA_DIR / "eval_100.jsonl"

    cfg_extra = json.dumps({
        "experiment_id": run_id,
        "start_model": cfg["start_model"],
        "train_file": cfg["train"],
        "val_file": cfg["val"],
    })

    cmd = [
        "torchrun", "--standalone", f"--nproc_per_node={N_GPUS}",
        str(TRAIN_SCRIPT),
        start_dir,
        str(run_dir),
        "--train", str(train_path),
        "--val", str(val_path),
        "--name", run_id,
        "--epochs", str(cfg["epochs"]),
        "--micro-batch", "8",
        "--grad-accum", "4",
        "--lr-encoder", str(cfg["lr_encoder"]),
        "--lr-head", str(cfg["lr_head"]),
        "--max-len", "1024",
        "--head-max-len", "256",
        "--cfg-extra", cfg_extra,
    ]
    if cfg.get("pick_best"):
        cmd.append("--pick-best")

    print("Launching:", " ".join(cmd))
    t_run = time.time()
    proc = subprocess.run(cmd, check=True)
    train_s = round(time.time() - t_run, 1)
    print(f"\nTraining finished in {train_s/60:.1f} min. Running post-training evaluation...")

    # Evaluate calibrated model on held-out val + unseen eval_100
    val_metrics = evaluate_checkpoint(run_dir, val_path, run_dir / "val_predictions.jsonl")
    eval100_metrics = evaluate_checkpoint(run_dir, eval100_path, run_dir / "eval_100_predictions.jsonl")
    # Honest threshold transfer: apply val's best macro-F1 threshold to eval_100 (zero leakage)
    e100_preds = [json.loads(l) for l in (run_dir / "eval_100_predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_thr = val_metrics["best_threshold"]["threshold"]
    eval100_metrics["at_val_threshold"] = eval_at_threshold(e100_preds, val_thr)

    train_log = json.loads((run_dir / "train_log.json").read_text(encoding="utf-8"))
    run_summary = {
        "run_id": run_id,
        "commit_pair": COMMIT_PAIR,
        "desc": cfg["desc"],
        "config": cfg,
        "n_gpus": N_GPUS,
        "train_rows": train_log["train_rows"],
        "val_rows": train_log["val_rows"],
        "selected_epoch": train_log.get("selected_epoch"),
        "train_seconds": train_s,
        "train_min": round(train_s / 60.0, 2),
        "val_eval": val_metrics,
        "eval_100": eval100_metrics,
    }
    (run_dir / "quick_eval.json").write_text(
        json.dumps({"val": val_metrics, "eval_100": eval100_metrics}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "run_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"[{run_id}] VAL: acc={val_metrics['accuracy']*100:.1f}% mf1={val_metrics['macro_f1']:.3f} "
        f"pos_rec={val_metrics['pos_recall']*100:.1f}% neg_spec={val_metrics['neg_specificity']*100:.1f}% auc={val_metrics['roc_auc']}"
    )
    if val_metrics.get("youtube"):
        ym = val_metrics["youtube"]
        print(f"           VAL (YouTube): acc={ym['accuracy']*100:.1f}% pos_rec={ym['pos_recall']*100:.1f}% neg_spec={ym['neg_specificity']*100:.1f}% mf1={ym['macro_f1']:.3f}")
    eb = eval100_metrics["best_threshold"]
    ev = eval100_metrics["at_val_threshold"]
    print(
        f"           EVAL_100 (@0.50): acc={eval100_metrics['accuracy']*100:.1f}% mf1={eval100_metrics['macro_f1']:.3f} "
        f"TP={eval100_metrics['tp']} TN={eval100_metrics['tn']} FP={eval100_metrics['fp']} FN={eval100_metrics['fn']} "
        f"auc={eval100_metrics['roc_auc']}"
    )
    print(
        f"           EVAL_100 (@val_thr={ev['threshold']:.2f}): acc={ev['accuracy']*100:.1f}% mf1={ev['macro_f1']:.3f} "
        f"TP={ev['tp']} TN={ev['tn']} FP={ev['fp']} FN={ev['fn']} | "
        f"oracle_best(@{eb['threshold']:.2f}): acc={eb['accuracy']*100:.1f}% mf1={eb['macro_f1']:.3f}"
    )

    # Immediately upload full run folder (checkpoint + logs + preds + summary) to Hugging Face
    print(f"\nUploading runs/{run_id} -> https://huggingface.co/{HF_REPO_ID} ...")
    hf_api.upload_folder(
        folder_path=str(run_dir),
        path_in_repo=f"runs/{run_id}",
        repo_id=HF_REPO_ID,
        repo_type="model",
        commit_message=(
            f"Add {run_id}: val_mf1={val_metrics['macro_f1']:.3f}, "
            f"eval100_acc={eval100_metrics['accuracy']*100:.1f}%"
        ),
    )
    update_hf_leaderboard(run_summary)
    print(f"Uploaded runs/{run_id} and updated HF leaderboard!")

    completed_summaries.append(run_summary)

    # Free heavy weight files locally after confirmed upload (keeps logs & predictions in Kaggle output)
    if CLEAN_WEIGHTS_AFTER_UPLOAD:
        for heavy in (run_dir / "model.safetensors", run_dir / "encoder"):
            if heavy.is_dir():
                shutil.rmtree(heavy, ignore_errors=True)
            elif heavy.is_file():
                heavy.unlink(missing_ok=True)
        print(f"Cleaned local heavy weights for {run_id} (safely stored on HF).")
'''

CELL_7_SUMMARY = r'''
# ==============================================================================
# 7. COMMIT SUMMARY TABLE
# ==============================================================================
if completed_summaries:
    rows_tbl = []
    for s in completed_summaries:
        vm, em = s["val_eval"], s["eval_100"]
        rows_tbl.append({
            "Run": s["run_id"],
            "Epoch": f"{s['selected_epoch']}/{s['config']['epochs']}",
            "Time (min)": s["train_min"],
            "Val Acc": f"{vm['accuracy']*100:.1f}%",
            "Val Macro F1": vm["macro_f1"],
            "Val Pos Rec": f"{vm['pos_recall']*100:.1f}%",
            "Val Neg Spec": f"{vm['neg_specificity']*100:.1f}%",
            "Val YT Rec": f"{vm['youtube']['pos_recall']*100:.1f}%" if vm.get("youtube") else "—",
            "Eval100 Acc": f"{em['accuracy']*100:.1f}%",
            "Eval100 TP/TN/FP/FN": f"{em['tp']}/{em['tn']}/{em['fp']}/{em['fn']}",
            "Eval100 @ValThr": f"{em['at_val_threshold']['accuracy']*100:.1f}% (@{em['at_val_threshold']['threshold']:.2f})" if em.get("at_val_threshold") else "—",
            "Eval100 AUC": em["roc_auc"],
        })
    display(pd.DataFrame(rows_tbl))
else:
    print("No new runs executed in this commit (all queued runs were already on HF).")
print(f"\nAll artifacts organized at: https://huggingface.co/{HF_REPO_ID}")
'''

# Validate Python syntax of all code cells AND embedded train_ddp.py!
for name, src in [
    ("CELL_1_CFG", CELL_1_CFG),
    ("CELL_2_ENV", CELL_2_ENV),
    ("CELL_3_DATA_HF", CELL_3_DATA_HF),
    ("TRAIN_DDP_CODE", TRAIN_DDP_CODE),
    ("CELL_4_WRITE_DDP", CELL_4_WRITE_DDP),
    ("CELL_5_HELPERS", CELL_5_HELPERS),
    ("CELL_6_RUNNER", CELL_6_RUNNER),
    ("CELL_7_SUMMARY", CELL_7_SUMMARY),
]:
    ast.parse(src, filename=name)
print("AST syntax check PASSED for all cells and embedded train_ddp.py!")

nb = {
    "cells": [
        md_cell(CELL_0_MD, "c0_overview"),
        code_cell(CELL_1_CFG, "c1_config"),
        code_cell(CELL_2_ENV, "c2_env"),
        code_cell(CELL_3_DATA_HF, "c3_data_hf"),
        code_cell(CELL_4_WRITE_DDP, "c4_train_ddp"),
        code_cell(CELL_5_HELPERS, "c5_helpers"),
        code_cell(CELL_6_RUNNER, "c6_runner"),
        code_cell(CELL_7_SUMMARY, "c7_summary"),
    ],
    "metadata": {
        "accelerator": "GPU",
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Generated Kaggle notebook -> {NB_PATH} ({NB_PATH.stat().st_size:,} bytes)")
