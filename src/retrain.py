"""Retrain the classifier head on corpus fingerprints + parent feedback.

The new head is published only if it beats the current one on the fixed test
set (the Donate-a-Cry test fold, which feedback never touches):
  * macro-F1 must not go down, and
  * pain recall must not go down (missing pain is the costly mistake).

Usage:
    # once per embedder version: fingerprint the corpus clips
    python -m src.retrain embed-corpus --checkpoint models/cnn.pt

    # whenever you like (e.g. weekly): retrain, compare, maybe publish
    python -m src.retrain run
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import feedback_db

CLASSES = ["hungry", "tired", "pain", "burp"]  # same order as src.models.CLASSES
DEFAULT_CORPUS = Path("data/processed/corpus_embeddings.npz")
DEFAULT_REGISTRY = Path("models/registry.json")
HEADS_DIR = Path("models/heads")


# ---------------------------------------------------------------- head helpers

def new_head():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=5000, C=0.5),
    )


def head_probs(head, X):
    """Probabilities as an (n, len(CLASSES)) array in CLASSES order,
    even if some class was missing when the head was trained."""
    X = np.atleast_2d(X)
    raw = head.predict_proba(X)
    out = np.zeros((len(X), len(CLASSES)))
    for j, c in enumerate(head.classes_):
        out[:, CLASSES.index(c)] = raw[:, j]
    return out


def evaluate(head, X, y):
    pred = np.array(CLASSES)[head_probs(head, X).argmax(1)]
    recalls = recall_score(y, pred, labels=CLASSES, average=None, zero_division=0)
    return {
        "macro_f1": round(float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)), 4),
        "recall": {c: round(float(r), 4) for c, r in zip(CLASSES, recalls)},
        "n_test": int(len(y)),
    }


def is_better(candidate, current):
    if current is None:
        return True
    return (candidate["macro_f1"] >= current["macro_f1"]
            and candidate["recall"]["pain"] >= current["recall"]["pain"])


# ---------------------------------------------------------------- registry

def load_registry(path=DEFAULT_REGISTRY):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {"current": None, "history": []}


def load_current_head(registry_path=DEFAULT_REGISTRY):
    """(head, registry entry) for the published head, or (None, None)."""
    reg = load_registry(registry_path)
    cur = reg["current"]
    if cur is None:
        return None, None
    return joblib.load(Path(registry_path).parent / cur["file"]), cur


# ---------------------------------------------------------------- corpus

def embed_corpus(splits_csv, checkpoint, out=DEFAULT_CORPUS):
    """Fingerprint every clip in splits.csv with the frozen embedder."""
    import pandas as pd

    from src.features import audio_to_mels
    from src.models import Embedder

    df = pd.read_csv(splits_csv)
    emb = Embedder(checkpoint)
    X = np.stack([emb.embed_windows(audio_to_mels(p)) for p in df["path"]])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=X, label=df["label"].to_numpy(str), split=df["split"].to_numpy(str),
             app_id=df["app_id"].to_numpy(str), embedder_version=emb.version)
    print(f"Fingerprinted {len(X)} clips with {emb.version} -> {out}")


def load_corpus(path=DEFAULT_CORPUS):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


# ---------------------------------------------------------------- retrain

def retrain(corpus, con, registry_path=DEFAULT_REGISTRY, dry_run=False):
    """Fit a candidate head, compare it with the current one, publish if better.

    `corpus` is the dict from load_corpus(); `con` a feedback_db connection.
    Returns a report dict.
    """
    version = str(corpus["embedder_version"])
    train = corpus["split"] == "train"
    test = corpus["split"] == "test"
    X_test, y_test = corpus["X"][test], corpus["label"][test]

    fb_X, fb_y, fb_w, fb_clients = feedback_db.training_examples(con, version)
    X = corpus["X"][train]
    y = corpus["label"][train]
    w = np.ones(len(y))
    if len(fb_y):
        X = np.vstack([X, fb_X])
        y = np.concatenate([y, fb_y.astype(str)])
        w = np.concatenate([w, fb_w])

    candidate = new_head()
    candidate.fit(X, y, logisticregression__sample_weight=w)
    cand_metrics = evaluate(candidate, X_test, y_test)

    current, cur_entry = load_current_head(registry_path)
    if cur_entry is not None and cur_entry["embedder_version"] != version:
        current, cur_entry = None, None  # new embedder: old head can't be compared
    cur_metrics = evaluate(current, X_test, y_test) if current is not None else None

    new_feedback = cur_entry is None or len(fb_y) != cur_entry.get("feedback_examples")
    if not new_feedback:
        promote, reason = False, "no new feedback since the current model"
    elif is_better(cand_metrics, cur_metrics):
        promote, reason = True, "first model" if cur_entry is None else "matched or beat current model"
    else:
        promote, reason = False, "worse than current model on the fixed test set"

    report = {
        "embedder_version": version,
        "corpus_examples": int(train.sum()),
        "feedback_examples": int(len(fb_y)),
        "feedback_clients": int(len(set(fb_clients))),
        "candidate": cand_metrics,
        "current": cur_metrics,
        "published": bool(promote and not dry_run),
        "reason": reason + (" (dry run)" if dry_run else ""),
    }

    if promote and not dry_run:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        model_version = f"head-{stamp}"
        registry_path = Path(registry_path)
        heads_dir = registry_path.parent / HEADS_DIR.name
        heads_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(candidate, heads_dir / f"{model_version}.joblib")

        reg = load_registry(registry_path)
        entry = {
            "model_version": model_version,
            "file": f"{HEADS_DIR.name}/{model_version}.joblib",
            "embedder_version": version,
            "metrics": cand_metrics,
            "feedback_examples": report["feedback_examples"],
            "published_at": stamp,
        }
        if reg["current"]:
            reg["history"].append(reg["current"])
        reg["current"] = entry
        registry_path.write_text(json.dumps(reg, indent=2))
        report["model_version"] = model_version
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("embed-corpus", help="fingerprint the corpus with the frozen embedder")
    e.add_argument("--splits", default="data/splits.csv")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--out", default=DEFAULT_CORPUS, type=Path)

    r = sub.add_parser("run", help="retrain the head and publish if better")
    r.add_argument("--corpus", default=DEFAULT_CORPUS, type=Path)
    r.add_argument("--db", default=feedback_db.DEFAULT_DB, type=Path)
    r.add_argument("--registry", default=DEFAULT_REGISTRY, type=Path)
    r.add_argument("--dry-run", action="store_true", help="evaluate but don't publish")

    args = ap.parse_args()
    if args.cmd == "embed-corpus":
        embed_corpus(args.splits, args.checkpoint, args.out)
    else:
        con = feedback_db.connect(args.db)
        report = retrain(load_corpus(args.corpus), con, args.registry, args.dry_run)
        report["real_world"] = feedback_db.agreement_stats(con)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
