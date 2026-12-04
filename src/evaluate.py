"""Clip-level metrics.

The CNN predicts per 3 s window; a parent records one clip. Window
probabilities are averaged per clip before scoring, which is also what the API
does. Accuracy is deliberately not the headline number: always answering
"hungry" would score ~89% on this corpus.

Usage:
    python -m src.evaluate --checkpoint models/cnn.pt            # test fold
    python -m src.evaluate --checkpoint models/cnn.pt --fold 1   # one dev fold
"""
import argparse

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score

CLASSES = ["hungry", "tired", "pain", "burp"]


def clip_probs(window_probs, clip_ids):
    """Average window probabilities per clip. Returns (clip_ids_sorted, probs)."""
    window_probs = np.asarray(window_probs, dtype=float)
    clip_ids = np.asarray(clip_ids)
    ids = np.unique(clip_ids)
    return ids, np.stack([window_probs[clip_ids == i].mean(0) for i in ids])


def clip_metrics(y_true, probs, classes=CLASSES):
    """y_true: class indices per clip; probs: (n_clips, n_classes)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(probs).argmax(1)
    labels = list(range(len(classes)))
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "recall": {c: round(float(r), 4) for c, r in zip(classes, recalls)},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "n_clips": int(len(y_true)),
    }


def format_metrics(m, classes=CLASSES):
    lines = [f"clips: {m['n_clips']}   macro-F1: {m['macro_f1']:.3f}",
             "recall: " + "  ".join(f"{c} {m['recall'][c]:.2f}" for c in classes),
             "confusion (rows = true, cols = predicted):",
             "        " + " ".join(f"{c[:6]:>7}" for c in classes)]
    for c, row in zip(classes, m["confusion"]):
        lines.append(f"{c[:7]:>7} " + " ".join(f"{v:>7}" for v in row))
    return "\n".join(lines)


def main():
    import pandas as pd
    import torch

    from src.dataset import CryWindowDataset
    from src.train import load_model, predict_windows

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="models/cnn.pt")
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--fold", type=int, help="dev fold to score (default: the test split)")
    args = ap.parse_args()

    df = pd.read_csv(args.splits)
    df = df[df["fold"] == args.fold] if args.fold is not None else df[df["split"] == "test"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model(args.checkpoint, device)
    ds = CryWindowDataset(df)
    _, probs = clip_probs(predict_windows(model, ds, device), ds.clip_ids)
    y = [CLASSES.index(lbl) for lbl in df["label"]]
    print(f"checkpoint {args.checkpoint} ({ckpt.get('embedder_version')})")
    print(format_metrics(clip_metrics(y, probs)))


if __name__ == "__main__":
    main()
