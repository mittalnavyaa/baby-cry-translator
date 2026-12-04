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

**1. Download the Donate-a-Cry corpus** (ODbL licence, 457 cleaned 8 kHz WAV clips):

```bash
git clone https://github.com/gveres/donateacry-corpus data/raw/donateacry-corpus
```

**2. Build the splits:**

```bash
python -m src.dataset
```

This parses the tags in each filename, keeps the four model classes, and writes `data/splits.csv` with 5 folds. Fold 0 is the held-out test set. Clips from the same app install (the closest thing to a baby ID) always stay in the same fold, so the model can't score well by recognising a baby or a phone.

What you get:

| Class | Clips | App installs |
|---|---|---|
| hungry | 382 | 205 |
| tired | 24 | 16 |
| pain (belly pain) | 16 | 7 |
| burp | 8 | 7 |

The data is heavily imbalanced and the rare classes come from very few babies, so use the class weights from `class_weights()`, report macro-F1 rather than accuracy, and treat scores on rare classes as rough. "Discomfort" (27 clips) is left out by default.

**3. Load it for training:**

```python
from src.dataset import load_fold, CryWindowDataset
train_df, val_df = load_fold("data/splits.csv", val_fold=1)
train_ds = CryWindowDataset(train_df)   # caches spectrograms in data/processed/mels
```

ESC-50 / AudioSet baby-cry clips will be added later for the cry vs. not-a-cry stage.

## Roadmap

- [x] Data loading + librosa feature pipeline
- [ ] Baseline CNN with group-aware evaluation
- [ ] Pretrained audio model (PANNs / YAMNet), augmentation, class weighting, calibration
- [ ] Cry / not-a-cry stage
- [ ] ONNX export + FastAPI + Docker
- [ ] Web frontend + public beta
- [ ] Privacy policy, disclaimers, feedback loop
