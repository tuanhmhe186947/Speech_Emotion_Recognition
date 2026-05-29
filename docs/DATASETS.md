# Dataset Notes

Raw datasets are not included in this repository. Download them from their official hosts or Kaggle mirrors and keep them under `data/raw/`.

## Supported Datasets

| Dataset | Expected root | Parser rule |
| --- | --- | --- |
| RAVDESS | `data/raw/RAVDESS/audio_speech_actors_01-24/` | Uses the third dash-separated token in filenames such as `03-01-05-01-02-01-12.wav`. RAVDESS `calm` is merged into `neutral` to match the baseline label set. |
| CREMA-D | `data/raw/CREMA-D/AudioWAV/` | Uses the third underscore-separated token in filenames such as `1001_DFA_ANG_XX.wav`. |
| TESS | `data/raw/TESS/TESS Toronto emotional speech set data/` | Uses the final underscore-separated emotion token. TESS `ps` is mapped to `surprise`. |
| SAVEE | `data/raw/SAVEE/` | Uses the emotion prefix after the speaker token, for example `DC_sa01.wav`. |

## Label Set

The package normalizes all supported datasets to:

```text
angry, disgust, fear, happy, neutral, sad, surprise
```

## Reproducibility Guidance

- Keep raw audio immutable.
- Rebuild `data/processed/metadata.csv` from raw data instead of editing it manually.
- Split by original audio file before feature augmentation.
- Do not commit data, model checkpoints, generated reports, or Kaggle credentials.
- When publishing results, report dataset versions, train/validation/test counts, random seed, and whether speaker-independent splitting was used.
