"""API tests with a fake model, so they run without a trained checkpoint."""
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from api import main  # noqa: E402
from src import feedback_db  # noqa: E402


class FakePredictor:
    embedder_version = "v1"
    model_version = "head-test"

    def __init__(self, probs):
        self.probs = probs

    def predict(self, y):
        return np.ones(8, dtype=np.float32), self.probs


@pytest.fixture
def client(monkeypatch):
    con = feedback_db.connect(":memory:")
    fake = FakePredictor({"hungry": 0.72, "tired": 0.1, "pain": 0.08, "burp": 0.1})
    main.app.dependency_overrides[main.get_db] = lambda: con
    main.app.dependency_overrides[main.get_predictor] = lambda: fake
    monkeypatch.setattr(main, "decode_audio", lambda data: (np.zeros(8000), None))
    yield TestClient(main.app), con, fake
    main.app.dependency_overrides.clear()


def _post(c, improve, client_id="abc"):
    return c.post(
        "/predict",
        files={"file": ("cry.webm", b"fake-bytes", "audio/webm")},
        data={"improve": str(improve).lower()},
        headers={"X-Client-Id": client_id},
    )


def test_no_opt_in_stores_nothing(client):
    c, con, _ = client
    r = _post(c, improve=False).json()
    assert r["prediction"] == "hungry" and r["confidence"] == "high"
    assert r["prediction_id"] is None and r["feedback"] is None
    assert con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0


def test_opt_in_then_feedback_then_delete(client):
    c, con, _ = client
    r = _post(c, improve=True).json()
    assert r["feedback"]["question"] == "What settled your baby?"

    ok = c.post("/feedback", json={"prediction_id": r["prediction_id"], "settled_by": "sleep"},
                headers={"X-Client-Id": "abc"})
    assert ok.status_code == 200
    dup = c.post("/feedback", json={"prediction_id": r["prediction_id"], "settled_by": "sleep"},
                 headers={"X-Client-Id": "abc"})
    assert dup.status_code == 409
    assert c.get("/stats").json() == {"answers": 1, "agreement": 0.0}

    assert c.request("DELETE", "/me", headers={"X-Client-Id": "abc"}).json() == {"deleted_predictions": 1}


def test_feedback_from_another_client_is_rejected(client):
    c, _, _ = client
    pid = _post(c, improve=True, client_id="owner").json()["prediction_id"]
    r = c.post("/feedback", json={"prediction_id": pid, "settled_by": "feeding"},
               headers={"X-Client-Id": "someone-else"})
    assert r.status_code == 404


def test_low_confidence_is_uncertain_and_pain_note_shown(client):
    c, _, fake = client
    fake.probs = {"hungry": 0.35, "tired": 0.2, "pain": 0.3, "burp": 0.15}
    r = _post(c, improve=False).json()
    assert r["prediction"] == "uncertain" and r["most_likely"] == "hungry"
    assert r["pain_note"]
