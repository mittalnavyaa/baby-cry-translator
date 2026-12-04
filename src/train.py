"""Train the baseline CNN (the future embedder) on Donate-a-Cry.

    python -m src.train --cv      # 4-fold cross-validation: how good is this setup?
    python -m src.train           # train on dev folds, early-stop on fold 1, save models/cnn.pt

How the imbalance (382 hungry vs 8 burp clips) is handled:
  * Balanced sampling: every class gets the same share of each batch, every
    clip the same share of its class, every window the same share of its clip.
  * SpecAugment on training windows so repeated rare clips look different.
  * Label smoothing and early stopping on validation macro-F1 (clip level).

Every run saves a new embedder version in the checkpoint. Feedback collected
with an older version is not used to retrain heads for the new one, so train
this once before launch, then improve only the head with src/retrain.py.
"""
import argparse
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.augment import SpecAugment
from src.dataset import CACHE_DIR, CLASSES, DEFAULT_SPLITS, CryWindowDataset, window_sample_weights
from src.evaluate import clip_metrics, clip_probs, format_metrics
from src.models import BaselineCNN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_windows(model, ds, device, batch_size=128):
    """Softmax probabilities for every window in a CryWindowDataset (no augmentation)."""
    model.eval()
    out = []
    for i in range(0, len(ds.windows), batch_size):
        x = torch.from_numpy(ds.windows[i:i + batch_size]).unsqueeze(1).to(device)
        out.append(torch.softmax(model(x), dim=1).cpu().numpy())
    return np.concatenate(out)


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = BaselineCNN()
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


def train_one(train_df, val_df, args, device, log=print):
    """Train on train_df, early-stop on val_df. Returns (model, best metrics, best epoch)."""
    cache = getattr(args, "cache_dir", CACHE_DIR)
    train_ds = CryWindowDataset(train_df, cache_dir=cache, transform=SpecAugment())
    val_ds = CryWindowDataset(val_df, cache_dir=cache)
    log(f"train: {len(train_df)} clips / {len(train_ds)} windows   "
        f"val: {len(val_df)} clips / {len(val_ds)} windows")

    model = BaselineCNN(dropout=args.dropout)
    model.set_normalization(train_ds.windows.mean(axis=(0, 2)), train_ds.windows.std(axis=(0, 2)))
    model.to(device)

    weights = window_sample_weights(train_ds.labels, train_ds.clip_ids)
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                    num_samples=len(train_ds), replacement=True)
    loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    y_val = [CLASSES.index(lbl) for lbl in val_df["label"]]

    best, best_state, best_epoch, stale = None, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        sched.step()

        _, probs = clip_probs(predict_windows(model, val_ds, device), val_ds.clip_ids)
        m = clip_metrics(y_val, probs)
        log(f"epoch {epoch:3d}  loss {total / n:.3f}  val macro-F1 {m['macro_f1']:.3f}  "
            f"pain recall {m['recall']['pain']:.2f}")

        if best is None or m["macro_f1"] > best["macro_f1"]:
            best, best_epoch, stale = m, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                log(f"early stop (no improvement for {args.patience} epochs)")
                break

    model.load_state_dict(best_state)
    return model, best, best_epoch


def cross_validate(df, args, device):
    dev = df[df["split"] == "train"]
    results = []
    for fold in sorted(dev["fold"].unique()):
        print(f"\n=== validation fold {fold} ===")
        set_seed(args.seed)
        _, m, ep = train_one(dev[dev["fold"] != fold], dev[dev["fold"] == fold], args, device)
        print(f"best epoch {ep}\n{format_metrics(m)}")
        results.append(m)

    f1 = np.array([m["macro_f1"] for m in results])
    print(f"\n=== cross-validation summary ({len(results)} folds) ===")
    print(f"macro-F1 {f1.mean():.3f} ± {f1.std():.3f}")
    for c in CLASSES:
        r = np.array([m["recall"][c] for m in results])
        print(f"  {c:7s} recall {r.mean():.2f} ± {r.std():.2f}")
    print("\nRare classes have 1-8 clips per fold, so expect large ± values.")


def train_and_save(df, args, device):
    out = Path(args.out)
    if out.exists() and not args.force:
        sys.exit(f"{out} already exists. A new CNN is a new embedder version, and feedback "
                 "collected with the old one won't be used for it. Re-run with --force if you're sure.")

    dev = df[df["split"] == "train"]
    set_seed(args.seed)
    model, m, ep = train_one(dev[dev["fold"] != args.val_fold], dev[dev["fold"] == args.val_fold], args, device)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    ckpt = {
        "model": {k: v.cpu() for k, v in model.state_dict().items()},
        "embedder_version": f"baseline-cnn-{stamp}",
        "classes": CLASSES,
        "val_fold": int(args.val_fold),
        "best_epoch": int(ep),
        "val_metrics": m,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)

    print(f"\nSaved {out} (embedder {ckpt['embedder_version']}, best epoch {ep})")
    print(format_metrics(m))
    print("\nNext:\n  python -m src.evaluate --checkpoint", out,
          "\n  python -m src.retrain embed-corpus --checkpoint", out,
          "\n  python -m src.retrain run")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default=DEFAULT_SPLITS, type=Path)
    ap.add_argument("--cv", action="store_true", help="cross-validate over dev folds, save nothing")
    ap.add_argument("--val-fold", default=1, type=int)
    ap.add_argument("--epochs", default=60, type=int)
    ap.add_argument("--patience", default=12, type=int)
    ap.add_argument("--batch-size", default=32, type=int)
    ap.add_argument("--lr", default=1e-3, type=float)
    ap.add_argument("--weight-decay", default=1e-2, type=float)
    ap.add_argument("--dropout", default=0.3, type=float)
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--out", default="models/cnn.pt", type=Path)
    ap.add_argument("--cache-dir", default=CACHE_DIR, type=Path, help="where spectrograms are cached")
    ap.add_argument("--force", action="store_true", help="overwrite an existing checkpoint")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    df = pd.read_csv(args.splits)
    if args.cv:
        cross_validate(df, args, device)
    else:
        train_and_save(df, args, device)


if __name__ == "__main__":
    main()
