# Speech Emotion Recognition

Production-ready research baseline for speech emotion recognition. The original Colab notebook has been refactored into a reproducible Python package with dataset indexing, leakage-aware splitting, feature extraction, CNN training, evaluation, and single-file prediction.

## What Changed

- Replaced hard-coded `/content` Colab paths with a reusable CLI.
- Moved reusable logic into `src/speech_emotion_recognition/`.
- Added deterministic train/validation/test splitting by original audio file before augmentation.
- Added configurable audio feature extraction with ZCR, RMS, and MFCC features.
- Added model artifacts: Keras model, scaler, label mapping, history, metrics, report, and confusion matrix.
- Added tests, lint configuration, CI, `.gitignore`, dataset documentation, and a model card.
- Moved the legacy notebook into `notebooks/` with outputs removed.

## Repository Layout

```text
.
├── src/speech_emotion_recognition/   # package code
├── tests/                            # unit tests for parsing and config
├── docs/                             # dataset notes and model card
├── notebooks/                        # cleaned legacy notebook
├── data/                             # local only, ignored by git
├── models/                           # local only, ignored by git
└── reports/                          # local only, ignored by git
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[training,dev]"
```

For CPU-only development where you only need parsing/tests, install without TensorFlow:

```bash
pip install -e ".[dev]"
```

## Prepare Data

Download the datasets yourself and keep them under `data/raw/`. Do not commit raw audio or Kaggle credentials.

Expected paths:

```text
data/raw/RAVDESS/audio_speech_actors_01-24/
data/raw/CREMA-D/AudioWAV/
data/raw/TESS/TESS Toronto emotional speech set data/
data/raw/SAVEE/
```

Build metadata:

```bash
ser index \
  --ravdess "data/raw/RAVDESS/audio_speech_actors_01-24" \
  --cremad "data/raw/CREMA-D/AudioWAV" \
  --tess "data/raw/TESS/TESS Toronto emotional speech set data" \
  --savee "data/raw/SAVEE" \
  --output "data/processed/metadata.csv"
```

## Train

```bash
ser train \
  --metadata "data/processed/metadata.csv" \
  --output-dir "models/baseline-cnn" \
  --epochs 50 \
  --batch-size 64
```

Training writes:

```text
models/baseline-cnn/
├── best_model.keras
├── final_model.keras
├── preprocessor.joblib
├── metrics.json
├── classification_report.csv
├── confusion_matrix.csv
├── history.csv
└── splits/
```

## Predict

```bash
ser predict \
  --audio "path/to/audio.wav" \
  --model "models/baseline-cnn/best_model.keras" \
  --preprocessor "models/baseline-cnn/preprocessor.joblib"
```

## Development Checks

```bash
ruff check .
pytest
```

## License

MIT. See `LICENSE`.

## Notes

This repo is a research baseline, not a clinical or forensic emotion detector. Speech emotion labels are acted and dataset-specific, so results may not transfer to real-world spontaneous speech without careful validation.
