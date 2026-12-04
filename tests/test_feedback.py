from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src import feedback_db as fdb
from src.retrain import CLASSES, evaluate, is_better, load_registry, retrain

T0 = datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc)
PROBS = {"hungry": 0.6, "tired": 0.2, "pain": 0.1, "burp": 0.1}


@pytest.fixture
def con():
    return fdb.connect(":memory:")


def _predict(con, client="c1", when=T0, emb=None, version="v1"):
    emb = np.ones(8, dtype=np.float32) if emb is None else emb
    return fdb.save_prediction(con, client, emb, PROBS, version, "head-x", when=when)


def test_feedback_maps_answer_to_label_and_weight(con):
    pid = _predict(con)
    assert fdb.save_feedback(con, pid, "sleep", when=T0 + timedelta(minutes=25)) == "tired"
    X, y, w, _ = fdb.training_examples(con, "v1")
    assert list(y) == ["tired"] and w[0] == 1.0 and X.shape == (1, 8)


def test_late_answers_count_half_and_very_late_rejected(con):
    late = _predict(con)
    fdb.save_feedback(con, late, "feeding", when=T0 + timedelta(hours=3))
    assert fdb.training_examples(con, "v1")[2][0] == 0.5

    too_late = _predict(con)
    with pytest.raises(fdb.FeedbackError):
        fdb.save_feedback(con, too_late, "feeding", when=T0 + timedelta(days=2))


def test_duplicate_unknown_and_invalid_feedback_rejected(con):
    pid = _predict(con)
    fdb.save_feedback(con, pid, "burping", when=T0 + timedelta(minutes=5))
    with pytest.raises(fdb.FeedbackError):
        fdb.save_feedback(con, pid, "sleep", when=T0 + timedelta(minutes=6))
    with pytest.raises(fdb.FeedbackError):
        fdb.save_feedback(con, "nope", "sleep")
    with pytest.raises(fdb.FeedbackError):
        fdb.save_feedback(con, pid, "dancing")


def test_unsure_and_other_embedder_versions_not_used(con):
    fdb.save_feedback(con, _predict(con), "unsure", when=T0 + timedelta(minutes=5))
    fdb.save_feedback(con, _predict(con, version="old"), "feeding", when=T0 + timedelta(minutes=5))
    X, y, w, _ = fdb.training_examples(con, "v1")
    assert len(y) == 0


def test_per_client_cap_and_same_answer_penalty(con):
    for i in range(30):
        pid = _predict(con, client="loud", when=T0 + timedelta(minutes=i))
        fdb.save_feedback(con, pid, "feeding", when=T0 + timedelta(minutes=i + 10))
    pid = _predict(con, client="quiet")
    fdb.save_feedback(con, pid, "pain", when=T0 + timedelta(minutes=10))

    _, y, w, clients = fdb.training_examples(con, "v1")
    loud = clients == "loud"
    assert loud.sum() == fdb.MAX_EXAMPLES_PER_CLIENT
    assert np.all(w[loud] == fdb.SAME_ANSWER_WEIGHT)
    assert w[clients == "quiet"][0] == 1.0


def test_delete_client_removes_predictions_and_feedback(con):
    pid = _predict(con, client="gone")
    fdb.save_feedback(con, pid, "sleep", when=T0 + timedelta(minutes=5))
    assert fdb.delete_client(con, "gone") == 1
    assert con.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 0


def test_agreement_stats(con):
    fdb.save_feedback(con, _predict(con), "feeding", when=T0 + timedelta(minutes=5))  # predicted hungry
    fdb.save_feedback(con, _predict(con), "sleep", when=T0 + timedelta(minutes=5))
    assert fdb.agreement_stats(con) == {"answers": 2, "agreement": 0.5}


# ------------------------------------------------------------------ retrain

def _fake_corpus(rng, n_per_class=40, dim=8):
    centers = {c: rng.normal(0, 3, dim) for c in CLASSES}
    X, label, split = [], [], []
    for c in CLASSES:
        for i in range(n_per_class):
            X.append(centers[c] + rng.normal(0, 1, dim))
            label.append(c)
            split.append("test" if i % 4 == 0 else "train")
    return {
        "X": np.array(X, dtype=np.float32), "label": np.array(label),
        "split": np.array(split), "embedder_version": np.array("v1"),
    }, centers


def test_retrain_publishes_first_head_then_gates_on_test_metrics(tmp_path, con):
    rng = np.random.default_rng(0)
    corpus, centers = _fake_corpus(rng)
    registry = tmp_path / "registry.json"

    first = retrain(corpus, con, registry)
    assert first["published"] and first["feedback_examples"] == 0
    assert load_registry(registry)["current"]["model_version"] == first["model_version"]

    # nothing new -> nothing published
    again = retrain(corpus, con, registry)
    assert not again["published"] and "no new feedback" in again["reason"]

    # good feedback near the true class centres gets used
    for i in range(10):
        c = CLASSES[i % 4]
        pid = _predict(con, client=f"p{i}", emb=(centers[c] + rng.normal(0, 1, 8)).astype(np.float32))
        answer = {"hungry": "feeding", "tired": "sleep", "pain": "pain", "burp": "burping"}[c]
        fdb.save_feedback(con, pid, answer, when=T0 + timedelta(minutes=20))
    second = retrain(corpus, con, registry)
    assert second["feedback_examples"] == 10 and second["current"] is not None
    assert second["published"]  # clean data keeps test scores, so it's published
    assert len(load_registry(registry)["history"]) == 1


def test_is_better_requires_no_drop_in_pain_recall():
    cur = {"macro_f1": 0.5, "recall": {"pain": 0.5}}
    assert not is_better({"macro_f1": 0.6, "recall": {"pain": 0.4}}, cur)
    assert is_better({"macro_f1": 0.6, "recall": {"pain": 0.5}}, cur)
    assert is_better({"macro_f1": 0.1, "recall": {"pain": 0.0}}, None)


def test_evaluate_reports_all_classes():
    rng = np.random.default_rng(1)
    corpus, _ = _fake_corpus(rng)
    from src.retrain import new_head

    head = new_head().fit(corpus["X"], corpus["label"])
    m = evaluate(head, corpus["X"], corpus["label"])
    assert set(m["recall"]) == set(CLASSES) and m["macro_f1"] > 0.8


def test_misleading_feedback_is_not_published(tmp_path, con):
    rng = np.random.default_rng(2)
    corpus, centers = _fake_corpus(rng)
    registry = tmp_path / "registry.json"
    retrain(corpus, con, registry)

    # 60 families all saying "burping" for cries that are really hunger
    for i in range(60):
        emb = (centers["hungry"] + rng.normal(0, 1, 8)).astype(np.float32)
        fdb.save_feedback(con, _predict(con, client=f"bad{i}", emb=emb), "burping",
                          when=T0 + timedelta(minutes=10))
    report = retrain(corpus, con, registry)
    assert not report["published"] and "worse" in report["reason"]
