"""Baby Cry Translator API.

POST   /predict   record -> probabilities (+ prediction_id if the parent opted in)
POST   /feedback  "what settled your baby?" for a prediction_id
DELETE /me        erase everything stored for this client
GET    /stats     how often predictions match parents' answers

Clients identify themselves with a random id the app generates on first launch
(header X-Client-Id). No names, emails, locations or audio are stored.

Run: uvicorn api.main:app --reload
"""
from functools import lru_cache
from typing import Literal, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from src import feedback_db

app = FastAPI(title="Baby Cry Translator")

MAX_BYTES = 2 * 1024 * 1024
UNCERTAIN_BELOW = 0.45
HIGH_ABOVE = 0.70
PAIN_WARNING_AT = 0.25
ASK_FEEDBACK_AFTER_S = 25 * 60

DISCLAIMER = (
    "Not a medical device. If crying is unusual, high-pitched or won't stop, "
    "or your baby has a fever or won't feed, contact a doctor."
)
PAIN_NOTE = (
    "Some signs of pain or discomfort. If your baby seems unwell, "
    "has a fever, or the crying is unusual, contact a doctor."
)
FEEDBACK_QUESTION = {
    "question": "What settled your baby?",
    "options": {
        "feeding": "Feeding",
        "sleep": "Sleep",
        "burping": "Burping",
        "pain": "They seemed in pain / saw a doctor",
        "unsure": "Not sure / nothing worked",
    },
}


@lru_cache
def get_predictor():
    from api.inference import Predictor  # loaded lazily so /health works without a model

    return Predictor()


def decode_audio(data):
    """Returns (signal, None) or (None, error message)."""
    from api.inference import AudioError, decode_upload

    try:
        return decode_upload(data), None
    except AudioError as exc:
        return None, str(exc)


@lru_cache
def get_db():
    return feedback_db.connect()


def confidence_label(top_p):
    if top_p < UNCERTAIN_BELOW:
        return "low"
    return "high" if top_p >= HIGH_ABOVE else "moderate"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    improve: bool = Form(False, description="Parent opted in to help improve predictions"),
    age_group: Optional[Literal["0-4w", "4-8w", "2-6m", "7m-2y", "2y+"]] = Form(None),
    x_client_id: Optional[str] = Header(None),
    predictor=Depends(get_predictor),
    con=Depends(get_db),
):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Recording too large (keep it under about 15 seconds).")
    y, error = decode_audio(data)
    del data  # the raw recording is never kept
    if error:
        raise HTTPException(422, error)

    embedding, probs = predictor.predict(y)
    top = max(probs, key=probs.get)
    confidence = confidence_label(probs[top])

    prediction_id = None
    if improve and x_client_id:
        prediction_id = feedback_db.save_prediction(
            con, x_client_id, embedding, probs,
            embedder_version=predictor.embedder_version,
            model_version=predictor.model_version,
            age_group=age_group,
        )

    return {
        "prediction": "uncertain" if confidence == "low" else top,
        "most_likely": top,
        "probabilities": probs,
        "confidence": confidence,
        "pain_note": PAIN_NOTE if probs["pain"] >= PAIN_WARNING_AT else None,
        "disclaimer": DISCLAIMER,
        "model_version": predictor.model_version,
        "prediction_id": prediction_id,
        "feedback": (
            {**FEEDBACK_QUESTION, "ask_after_seconds": ASK_FEEDBACK_AFTER_S}
            if prediction_id else None
        ),
    }


class Feedback(BaseModel):
    prediction_id: str
    settled_by: Literal["feeding", "sleep", "burping", "pain", "unsure"]


@app.post("/feedback")
def feedback(body: Feedback, x_client_id: Optional[str] = Header(None), con=Depends(get_db)):
    row = con.execute(
        "SELECT client_id FROM predictions WHERE id = ?", (body.prediction_id,)
    ).fetchone()
    if row is None or row["client_id"] != x_client_id:
        raise HTTPException(404, "Unknown prediction id.")
    try:
        feedback_db.save_feedback(con, body.prediction_id, body.settled_by)
    except feedback_db.FeedbackError as exc:
        raise HTTPException(409, str(exc))
    return {"thanks": "Your answer helps make predictions better for every parent."}


@app.delete("/me")
def delete_me(x_client_id: str = Header(...), con=Depends(get_db)):
    return {"deleted_predictions": feedback_db.delete_client(con, x_client_id)}


@app.get("/stats")
def stats(con=Depends(get_db)):
    return feedback_db.agreement_stats(con)
