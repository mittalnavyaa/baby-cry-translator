# Baby Cry Translator 👶🔊

Listens to a baby's cry and suggests the most likely reason: **hungry**, **tired**, **pain**, or **needs to burp**.

Audio is converted to log-mel spectrograms with `librosa` and classified by a CNN.

> ⚠️ **Not a medical device.** Predictions are suggestions based on cry patterns. If crying is unusual, high-pitched, persistent, or the baby has a fever or won't feed, contact a doctor.

## How it works

1. **Preprocess**: mono, 8 kHz, trim silence, split into 3 s windows
2. **Features**: 64-band log-mel spectrogram per window
3. **Fingerprint**: a frozen CNN (the *embedder*) turns the windows into one 256-number fingerprint per clip
4. **Classify**: a small *head* turns the fingerprint into probabilities for hungry / tired / pain / burp; low confidence returns `uncertain`
5. **Learn from parents**: opted-in parents say what settled the baby, and that answer plus the fingerprint (never the audio) becomes new training data

## Project structure

```
src/        features, augmentation, dataset, models, training, evaluation, export
api/        FastAPI service: /predict, /feedback, /me, /stats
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

## Training the CNN

```bash
python -m src.train --cv        # 4-fold cross-validation: how good is this setup? (saves nothing)
python -m src.train             # trains on the dev folds, early-stops on fold 1, saves models/cnn.pt
python -m src.evaluate          # scores models/cnn.pt on the held-out test fold
```

- Balanced sampling (each class gets an equal share of every batch), SpecAugment, label smoothing, early stopping on clip-level macro-F1.
- The first run computes all spectrograms and caches them in `data/processed/mels`; later runs are fast.
- Runs on CPU in minutes; uses a GPU automatically if PyTorch sees one.
- **Train the CNN once before launch.** Each run creates a new embedder version, and feedback collected with an older version isn't used for it. After launch, improve the model with `python -m src.retrain run` instead.

ESC-50 / AudioSet baby-cry clips will be added later for the cry vs. not-a-cry stage.

## Feedback loop (how the model improves)

No recordings are stored, ever. The raw audio exists only in memory while it's turned into a fingerprint.

1. `POST /predict` returns probabilities. If the parent opted in (`improve=true`, with the app's random `X-Client-Id` header), the server also saves the clip's **fingerprint** and returns a `prediction_id`.
2. About 25 minutes later the app asks **"What settled your baby?"** (Feeding / Sleep / Burping / They seemed in pain / Not sure) and sends it to `POST /feedback`.
3. `python -m src.retrain run` (e.g. weekly) retrains the head on the corpus plus feedback and **publishes it only if it does at least as well on the fixed test set** (macro-F1 and pain recall). The running API picks up a newly published model automatically.

Quality rules (`src/feedback_db.py`):

| Rule | Why |
|---|---|
| "Not sure" answers aren't used | No label, no training |
| Answers after 1 h count half; after 24 h are rejected | Memory fades |
| Max 20 answers per client | One family can't dominate |
| A client who always gives the same answer counts half | Likely tapping without thinking |
| Only explicit answers are labels, never the model's own guesses | Stops the model reinforcing its mistakes |
| Only feedback for the current embedder version is used | Fingerprints from another embedder don't fit |
| `DELETE /me` erases everything for a client | Parents stay in control |

`GET /stats` reports how often predictions match parents' answers: the real-world accuracy.

### Getting the first model live

```bash
python -m src.train                                      # trains models/cnn.pt
python -m src.retrain embed-corpus --checkpoint models/cnn.pt
python -m src.retrain run                                # publishes the first head
uvicorn api.main:app --reload
```

## Roadmap

- [x] Data loading + librosa feature pipeline
- [x] Baseline CNN with group-aware evaluation
- [ ] Pretrained audio model (PANNs / YAMNet), augmentation, class weighting, calibration
- [ ] Cry / not-a-cry stage
- [ ] ONNX export + FastAPI + Docker
- [ ] Web frontend + public beta
- [x] Feedback loop: fingerprint store, /feedback, gated retraining
- [ ] Privacy policy and in-app consent text
