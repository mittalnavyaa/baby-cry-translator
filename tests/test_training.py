import numpy as np
import pandas as pd
import pytest

from src.dataset import CLASSES, window_sample_weights
from src.evaluate import clip_metrics, clip_probs


def test_window_weights_balance_classes_and_clips():
    # clip 0: hungry, 4 windows; clip 1: hungry, 1 window; clip 2: burp, 2 windows
    labels = np.array([0, 0, 0, 0, 0, 3, 3])
    clips = np.array([0, 0, 0, 0, 1, 2, 2])
    w = window_sample_weights(labels, clips)
    assert np.isclose(w[labels == 0].sum(), w[labels == 3].sum())  # classes equal
    assert np.isclose(w[clips == 0].sum(), w[clips == 1].sum())     # clips equal within class


def test_clip_probs_average_windows_in_order():
    wp = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=float)
    ids, p = clip_probs(wp, [0, 0, 1])
    assert list(ids) == [0, 1]
    assert np.allclose(p[0], [0.5, 0.5, 0, 0]) and np.allclose(p[1], [0, 0, 1, 0])


def test_clip_metrics_macro_f1_punishes_always_hungry():
    y = [0] * 90 + [1, 2, 3] * 3
    always_hungry = np.tile([1.0, 0, 0, 0], (len(y), 1))
    m = clip_metrics(y, always_hungry)
    assert m["recall"]["hungry"] == 1.0 and m["recall"]["pain"] == 0.0
    assert m["macro_f1"] < 0.3


def test_short_training_run_saves_usable_checkpoint(tmp_path, monkeypatch):
    """Smoke test: trains for 2 epochs on random spectrograms. Needs torch + librosa."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("librosa")
    import src.features as features
    from src import train
    from src.models import EMBED_DIM, Embedder

    rng = np.random.default_rng(0)
    monkeypatch.setattr(features, "audio_to_mels",
                        lambda path: rng.normal(-40, 10, (2, 64, 188)).astype(np.float32))
    rows = [{"path": f"{tmp_path}/clip{i}.wav", "label": CLASSES[i % 4], "app_id": f"a{i}",
             "fold": i % 3, "split": "train"} for i in range(24)]
    splits = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(splits, index=False)

    out = tmp_path / "cnn.pt"
    monkeypatch.setattr("sys.argv", ["train", "--splits", str(splits), "--epochs", "2",
                                     "--out", str(out), "--cache-dir", str(tmp_path / "cache")])
    train.main()

    emb = Embedder(out)
    assert emb.version.startswith("baseline-cnn-")
    fp = emb.embed_windows(rng.normal(-40, 10, (3, 64, 188)).astype(np.float32))
    assert fp.shape == (EMBED_DIM,)
    assert torch.load(out)["val_fold"] == 1
