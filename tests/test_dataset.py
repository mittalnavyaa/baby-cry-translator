import pandas as pd

from src.dataset import CLASSES, check_no_leakage, class_weights, make_splits, parse_filename


def test_parse_android_filename():
    m = parse_filename("549a46d8-9c84-430e-ade8-97eae2bef787-1430130772174-1.7-m-48-bp.wav")
    assert m["app_id"] == "549a46d8-9c84-430e-ade8-97eae2bef787"
    assert m["label"] == "pain"
    assert m["gender"] == "m"
    assert m["age"] == "4-8w"
    assert m["timestamp"].year == 2015  # millisecond timestamp handled


def test_parse_ios_filename_lowercases_id():
    m = parse_filename("79FF400A-97E2-4701-987D-C7C850D5523C-1430089648-1.0-f-48-bu.wav")
    assert m["app_id"] == "79ff400a-97e2-4701-987d-c7c850d5523c"
    assert m["label"] == "burp"
    assert m["timestamp"].year == 2015


def test_parse_rejects_bad_names():
    assert parse_filename("README.md") is None
    assert parse_filename("549a46d8-9c84-430e-ade8-97eae2bef787-1430130772174-1.7-m-48-xx.wav") is None


def _fake_metadata():
    rows = []
    for i in range(60):
        label = CLASSES[i % len(CLASSES)]
        for k in range(1 + i % 3):  # several clips per app install
            rows.append({"app_id": f"id{i}", "label": label, "path": f"{i}_{k}.wav"})
    rows.append({"app_id": "idx", "label": "discomfort", "path": "x.wav"})
    return pd.DataFrame(rows)


def test_splits_group_by_app_id_and_drop_other_classes():
    df = make_splits(_fake_metadata(), n_folds=5)
    check_no_leakage(df)
    assert set(df["label"]) <= set(CLASSES)
    assert set(df["fold"]) == set(range(5))
    assert (df["split"] == "test").sum() > 0


def test_class_weights_favor_rare_classes():
    w = class_weights(["hungry"] * 90 + ["tired"] * 5 + ["pain"] * 3 + ["burp"] * 2)
    assert w[CLASSES.index("burp")] > w[CLASSES.index("hungry")]
