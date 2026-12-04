"""Donate-a-Cry corpus: metadata parsing, leakage-free splits, PyTorch dataset.

Filename format (from the corpus README):
    <app-uuid (36 chars)>-<unix time>-<app version>-<gender>-<age>-<reason>.wav
e.g. 549a46d8-9c84-430e-ade8-97eae2bef787-1430130772174-1.7-m-48-bp.wav

The app uuid identifies one app installation, which is the closest thing the
corpus has to a "baby ID". Clips from one uuid must never be split between
train and validation/test, or the model learns the baby (and the phone mic)
instead of the cry reason, and scores look far better than they really are.

Usage:
    python -m src.dataset            # build data/splits.csv and print stats
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DEFAULT_ROOT = Path("data/raw/donateacry-corpus/donateacry_corpus_cleaned_and_updated_data")
DEFAULT_SPLITS = Path("data/splits.csv")
CACHE_DIR = Path("data/processed/mels")

REASONS = {
    "hu": "hungry",
    "ti": "tired",
    "bp": "pain",       # "belly pain" in the corpus
    "bu": "burp",
    "dc": "discomfort",
    "lo": "lonely",
    "ch": "cold_hot",
    "sc": "scared",
    "dk": "unknown",
}
AGES = {"04": "0-4w", "48": "4-8w", "26": "2-6m", "72": "7m-2y", "22": "2y+"}

# Classes the model is trained on, in index order. Must match src.models.CLASSES.
CLASSES = ["hungry", "tired", "pain", "burp"]


def parse_filename(name):
    """Parse a Donate-a-Cry filename into its tags. Returns None if it doesn't match."""
    stem = Path(name).stem
    if len(stem) < 37 or stem[36] != "-":
        return None
    app_id, rest = stem[:36], stem[37:]
    parts = rest.split("-")
    if len(parts) != 5:
        return None
    ts, version, gender, age, reason = parts
    if reason not in REASONS:
        return None
    ts_s = int(ts) / 1000 if len(ts) > 10 else int(ts)  # Android uses milliseconds
    return {
        "app_id": app_id.lower(),  # iOS ids are upper case, Android lower case
        "timestamp": pd.to_datetime(ts_s, unit="s"),
        "app_version": version,
        "gender": gender,
        "age": AGES.get(age, age),
        "reason_code": reason,
        "label": REASONS[reason],
    }


def build_metadata(root=DEFAULT_ROOT):
    """One row per audio file, with parsed tags. Unparseable files are skipped."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"{root} not found. Clone the corpus first:\n"
            "  git clone https://github.com/gveres/donateacry-corpus data/raw/donateacry-corpus"
        )
    rows, skipped = [], []
    for path in sorted(root.rglob("*.wav")):
        meta = parse_filename(path.name)
        if meta is None:
            skipped.append(path.name)
            continue
        meta["path"] = path.as_posix()
        meta["folder"] = path.parent.name
        rows.append(meta)
    if skipped:
        print(f"Skipped {len(skipped)} files with unexpected names, e.g. {skipped[:3]}")
    return pd.DataFrame(rows)


def make_splits(df, classes=CLASSES, n_folds=5, test_fold=0, seed=42):
    """Assign each clip a fold so that no app_id appears in two folds.

    Folds are stratified by label as far as the grouping allows. One fold is
    marked 'test' (hold it out until the very end); the rest are 'train' and
    carry their fold number for cross-validation.
    """
    df = df[df["label"].isin(classes)].reset_index(drop=True).copy()
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    df["fold"] = -1
    for fold, (_, idx) in enumerate(sgkf.split(df, df["label"], groups=df["app_id"])):
        df.loc[idx, "fold"] = fold
    df["split"] = np.where(df["fold"] == test_fold, "test", "train")
    return df


def check_no_leakage(df):
    """Raise if any app_id appears in more than one fold."""
    folds_per_id = df.groupby("app_id")["fold"].nunique()
    leaked = folds_per_id[folds_per_id > 1]
    if len(leaked):
        raise AssertionError(f"{len(leaked)} app ids span several folds: {list(leaked.index[:5])}")


def class_weights(labels, classes=CLASSES):
    """Inverse-frequency weights (mean 1) for weighted cross-entropy."""
    counts = pd.Series(labels).value_counts().reindex(classes).fillna(0).to_numpy(float)
    w = np.where(counts > 0, counts.sum() / (len(classes) * np.maximum(counts, 1)), 0.0)
    return w / w[w > 0].mean()


def window_sample_weights(labels, clip_ids):
    """Sampling weight per window so that each class, each clip within a class,
    and each window within a clip get equal shares. Sums to the number of classes present."""
    labels, clip_ids = np.asarray(labels), np.asarray(clip_ids)
    windows_per_clip = pd.Series(clip_ids).value_counts()
    clip_label = pd.Series(labels, index=clip_ids).groupby(level=0).first()
    clips_per_class = clip_label.value_counts()
    return np.array([
        1.0 / (clips_per_class[lbl] * windows_per_clip[cid])
        for lbl, cid in zip(labels, clip_ids)
    ])


def summarize(df):
    print(f"{len(df)} clips from {df['app_id'].nunique()} app installs\n")
    print("Clips per class and fold:")
    print(pd.crosstab(df["label"], df["fold"], margins=True), "\n")
    print("App installs per class:")
    print(df.groupby("label")["app_id"].nunique().to_string(), "\n")
    print("Class weights:", {c: round(float(w), 2) for c, w in zip(CLASSES, class_weights(df["label"]))})


class CryWindowDataset:
    """PyTorch dataset of 3 s log-mel windows.

    Each clip is split into overlapping windows; every window becomes one
    training sample carrying its clip's label. `clip_ids` lets evaluation
    average window predictions back into one prediction per clip.
    Spectrograms are cached in data/processed/mels so librosa runs once per file.
    """

    def __init__(self, df, classes=CLASSES, cache_dir=CACHE_DIR, transform=None):
        from src.features import audio_to_mels  # imported here so metadata tools work without librosa

        self.classes = classes
        self.transform = transform
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        windows, labels, clip_ids = [], [], []
        for clip_idx, row in enumerate(df.itertuples()):
            cache = cache_dir / (Path(row.path).stem + ".npy")
            if cache.exists():
                mels = np.load(cache)
            else:
                mels = audio_to_mels(row.path)
                np.save(cache, mels)
            windows.extend(mels)
            labels.extend([classes.index(row.label)] * len(mels))
            clip_ids.extend([clip_idx] * len(mels))

        self.windows = np.stack(windows).astype(np.float32)
        self.labels = np.array(labels, dtype=np.int64)
        self.clip_ids = np.array(clip_ids, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        import torch

        x = torch.from_numpy(self.windows[i]).unsqueeze(0)  # (1, n_mels, frames)
        if self.transform is not None:
            x = self.transform(x)
        return x, int(self.labels[i])


def load_fold(splits_csv=DEFAULT_SPLITS, val_fold=1):
    """Return (train_df, val_df) for one cross-validation round. Test fold is excluded."""
    df = pd.read_csv(splits_csv)
    dev = df[df["split"] == "train"]
    return dev[dev["fold"] != val_fold], dev[dev["fold"] == val_fold]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT, type=Path)
    ap.add_argument("--out", default=DEFAULT_SPLITS, type=Path)
    ap.add_argument("--folds", default=5, type=int)
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()

    meta = build_metadata(args.root)
    splits = make_splits(meta, n_folds=args.folds, seed=args.seed)
    check_no_leakage(splits)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(args.out, index=False)
    summarize(splits)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
