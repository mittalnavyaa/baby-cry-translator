"""FastAPI inference service (placeholder until a model is trained)."""
from fastapi import FastAPI, File, HTTPException, UploadFile

app = FastAPI(title="Baby Cry Translator")

MAX_BYTES = 2 * 1024 * 1024
DISCLAIMER = (
    "Not a medical device. If crying is unusual, high-pitched or won't stop, "
    "or your baby has a fever or won't feed, contact a doctor."
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Recording too large (max ~15 s).")
    # TODO: decode with ffmpeg/pydub -> features -> ONNX model
    raise HTTPException(503, "Model not trained yet.")
