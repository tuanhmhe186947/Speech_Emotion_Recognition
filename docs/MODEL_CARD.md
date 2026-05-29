# Model Card

## Model

Baseline 1D convolutional neural network for acted speech emotion recognition.

## Intended Use

This model is intended for research, coursework, and reproducible experimentation on public acted-emotion speech datasets.

## Out of Scope

Do not use this model as a clinical, forensic, hiring, education, or surveillance decision system. Emotion labels in the supported datasets are acted labels and do not reliably represent a speaker's real internal state.

## Data

Supported datasets:

- RAVDESS
- CREMA-D
- TESS
- SAVEE

The default label set is:

```text
angry, disgust, fear, happy, neutral, sad, surprise
```

## Features

The baseline extracts fixed-length vectors from each audio file:

- zero-crossing rate
- RMS energy
- MFCC coefficients

Training augmentation is applied only after train/validation/test splitting to reduce leakage from transformed copies of the same original file.

## Evaluation

The training command writes accuracy, loss, classification report, confusion matrix, split manifests, and training history. For publishable results, add speaker-independent evaluation and confidence intervals.

## Limitations

- Public acted-emotion datasets are controlled and may not match spontaneous real-world speech.
- Dataset imbalance can bias predictions.
- Background noise, language, microphone quality, and speaker demographics can change performance.
- The baseline uses handcrafted audio features and a compact CNN; stronger baselines may require spectrogram models, pretrained audio encoders, or speaker-independent validation.
