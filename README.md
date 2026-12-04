# Baby Cry Translator 👶🔊

Listens to a baby's cry and suggests the most likely reason: **hungry**, **tired**, **pain**, or **needs to burp**.

Audio is converted to log-mel spectrograms with `librosa` and classified by a CNN.

> ⚠️ **Not a medical device.** Predictions are suggestions based on cry patterns. If crying is unusual, high-pitched, persistent, or the baby has a fever or won't feed, contact a doctor.

## How it works

1. **Preprocess**: mono, 16 kHz, trim silence, split into 3 s windows
2. **Features**: 128-band log-mel spectrogram per window
3. **Stage A**: cry vs. not-a-cry
4. **Stage B**: cry reason classifier (hungry / tired / pain / burp)
5. **Aggregate**: average probabilities across windows; low confidence returns `uncertain`

## Project structure

```
src/        features, augmentation, dataset, models, training, evaluation, export
api/        FastAPI inference service (ONNX Runtime)
web/        browser frontend (record → predict)
data/       raw/ and processed/ audio (not committed)
notebooks/  exploration and error analysis
tests/      unit tests
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

ffmpeg is needed to decode browser recordings (webm/opus).

## Data

- [Donate-a-Cry corpus](https://github.com/gveres/donateacry-corpus): hungry, tired, belly pain, burping, discomfort
- ESC-50 / AudioSet baby-cry clips for the cry vs. not-a-cry stage

Split train/test **by baby/recording**, not by clip, to avoid leakage.

## Roadmap

- [ ] Data loading + librosa feature pipeline
- [ ] Baseline CNN with group-aware evaluation
- [ ] Pretrained audio model (PANNs / YAMNet), augmentation, class weighting, calibration
- [ ] Cry / not-a-cry stage
- [ ] ONNX export + FastAPI + Docker
- [ ] Web frontend + public beta
- [ ] Privacy policy, disclaimers, feedback loop
