"""Feedback store: predictions (as fingerprints, never audio) and parents' answers.

Flow:
  1. /predict saves a row in `predictions`: the clip's fingerprint, the
     probabilities shown, and a random client id. Only if the parent opted in.
  2. 20-30 min later the app asks "What settled your baby?" and /feedback saves
     the answer in `feedback`, with a quality weight.
  3. src/retrain.py reads labelled fingerprints via training_examples().

SQLite to start; the SQL is plain enough to move to Postgres later.
"""
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULT_DB = Path("data/feedback.db")

# Answer buttons in the app -> training label. None means "don't train on it".
SETTLED_BY = {
    "feeding": "hungry",
    "sleep": "tired",
    "burping": "burp",
    "pain": "pain",
    "unsure": None,
}

MAX_DELAY_S = 24 * 3600          # answers later than this are rejected
FULL_WEIGHT_DELAY_S = 3600       # answers within an hour count fully
MAX_EXAMPLES_PER_CLIENT = 20     # one family can't dominate the data
SAME_ANSWER_MIN = 5              # a client who always gives the same answer...
SAME_ANSWER_WEIGHT = 0.5         # ...has those answers down-weighted

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id               TEXT PRIMARY KEY,
    client_id        TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    embedder_version TEXT NOT NULL,
    model_version    TEXT NOT NULL,
    embedding        BLOB NOT NULL,
    probs            TEXT NOT NULL,
    predicted        TEXT NOT NULL,
    age_group        TEXT,
    hour_of_day      INTEGER
);
CREATE TABLE IF NOT EXISTS feedback (
    prediction_id TEXT PRIMARY KEY REFERENCES predictions(id) ON DELETE CASCADE,
    settled_by    TEXT NOT NULL,
    label         TEXT,
    created_at    TEXT NOT NULL,
    delay_s       REAL NOT NULL,
    weight        REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pred_client ON predictions(client_id);
"""


class FeedbackError(ValueError):
    """Bad feedback request (unknown prediction, duplicate answer, too late...)."""


def _now():
    return datetime.now(timezone.utc)


def connect(path=DEFAULT_DB):
    path = Path(path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


def save_prediction(con, client_id, embedding, probs, embedder_version, model_version,
                    age_group=None, when=None):
    """Store one prediction's fingerprint. Returns the new prediction id."""
    when = when or _now()
    pid = str(uuid.uuid4())
    emb = np.asarray(embedding, dtype=np.float32)
    predicted = max(probs, key=probs.get)
    con.execute(
        "INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?)",
        (pid, client_id, when.isoformat(), embedder_version, model_version,
         emb.tobytes(), json.dumps(probs), predicted, age_group, when.hour),
    )
    con.commit()
    return pid


def save_feedback(con, prediction_id, settled_by, when=None):
    """Record what settled the baby. Returns the stored label (None for 'unsure')."""
    if settled_by not in SETTLED_BY:
        raise FeedbackError(f"settled_by must be one of {sorted(SETTLED_BY)}")
    row = con.execute("SELECT created_at FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
    if row is None:
        raise FeedbackError("Unknown prediction id.")
    if con.execute("SELECT 1 FROM feedback WHERE prediction_id = ?", (prediction_id,)).fetchone():
        raise FeedbackError("Feedback already recorded for this prediction.")

    when = when or _now()
    delay = (when - datetime.fromisoformat(row["created_at"])).total_seconds()
    if delay < 0 or delay > MAX_DELAY_S:
        raise FeedbackError("Feedback window has closed for this prediction.")

    label = SETTLED_BY[settled_by]
    weight = 1.0 if delay <= FULL_WEIGHT_DELAY_S else 0.5
    con.execute(
        "INSERT INTO feedback VALUES (?,?,?,?,?,?)",
        (prediction_id, settled_by, label, when.isoformat(), delay, weight),
    )
    con.commit()
    return label


def training_examples(con, embedder_version, max_per_client=MAX_EXAMPLES_PER_CLIENT):
    """Labelled fingerprints for retraining, with quality weights applied.

    Returns (X, y, weights, client_ids). Only feedback for the current embedder
    version is used, 'unsure' answers are skipped, each client contributes at
    most `max_per_client` (their earliest) answers, and clients who always give
    the same answer are down-weighted.
    """
    rows = con.execute(
        """SELECT p.client_id, p.embedding, f.label, f.weight
           FROM feedback f JOIN predictions p ON p.id = f.prediction_id
           WHERE f.label IS NOT NULL AND p.embedder_version = ?
           ORDER BY p.client_id, p.created_at""",
        (embedder_version,),
    ).fetchall()

    by_client = {}
    for r in rows:
        by_client.setdefault(r["client_id"], []).append(r)

    X, y, w, clients = [], [], [], []
    for client, items in by_client.items():
        items = items[:max_per_client]
        labels = {r["label"] for r in items}
        penalty = SAME_ANSWER_WEIGHT if len(items) >= SAME_ANSWER_MIN and len(labels) == 1 else 1.0
        for r in items:
            X.append(np.frombuffer(r["embedding"], dtype=np.float32))
            y.append(r["label"])
            w.append(r["weight"] * penalty)
            clients.append(client)

    X = np.stack(X) if X else np.empty((0, 0), dtype=np.float32)
    return X, np.array(y, dtype=object), np.array(w, dtype=float), np.array(clients, dtype=object)


def agreement_stats(con):
    """How often the prediction matched the parent's answer (real-world accuracy)."""
    rows = con.execute(
        """SELECT p.predicted, f.label FROM feedback f
           JOIN predictions p ON p.id = f.prediction_id WHERE f.label IS NOT NULL"""
    ).fetchall()
    n = len(rows)
    agree = sum(r["predicted"] == r["label"] for r in rows)
    return {"answers": n, "agreement": round(agree / n, 3) if n else None}


def delete_client(con, client_id):
    """Erase everything stored for one client (the app's 'delete my data' button)."""
    cur = con.execute("DELETE FROM predictions WHERE client_id = ?", (client_id,))
    con.commit()
    return cur.rowcount
