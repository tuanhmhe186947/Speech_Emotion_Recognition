from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from speech_emotion_recognition.config import EMOTION_LABELS

RAVDESS_EMOTIONS = {
    1: "neutral",
    2: "neutral",
    3: "happy",
    4: "sad",
    5: "angry",
    6: "fear",
    7: "disgust",
    8: "surprise",
}

CREMAD_EMOTIONS = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

SAVEE_EMOTIONS = {
    "a": "angry",
    "d": "disgust",
    "f": "fear",
    "h": "happy",
    "n": "neutral",
    "sa": "sad",
    "su": "surprise",
}


@dataclass(frozen=True)
class AudioRecord:
    path: Path
    emotion: str
    dataset: str
    speaker: str | None = None

    def to_dict(self) -> dict[str, str]:
        return {
            "path": str(self.path),
            "emotion": self.emotion,
            "dataset": self.dataset,
            "speaker": self.speaker or "",
        }


def index_ravdess(root: str | Path) -> list[AudioRecord]:
    root = _validate_root(root, "RAVDESS")
    records: list[AudioRecord] = []

    for path in _iter_audio(root):
        parts = path.stem.split("-")
        if len(parts) < 3:
            continue

        try:
            emotion_id = int(parts[2])
        except ValueError:
            continue

        emotion = RAVDESS_EMOTIONS.get(emotion_id)
        if emotion is None:
            continue

        speaker = parts[-1] if len(parts) >= 7 else path.parent.name
        records.append(AudioRecord(path=path, emotion=emotion, dataset="ravdess", speaker=speaker))

    return records


def index_cremad(root: str | Path) -> list[AudioRecord]:
    root = _validate_root(root, "CREMA-D")
    records: list[AudioRecord] = []

    for path in _iter_audio(root):
        parts = path.stem.split("_")
        if len(parts) < 3:
            continue

        emotion = CREMAD_EMOTIONS.get(parts[2].upper())
        if emotion is None:
            continue

        records.append(AudioRecord(path=path, emotion=emotion, dataset="cremad", speaker=parts[0]))

    return records


def index_tess(root: str | Path) -> list[AudioRecord]:
    root = _validate_root(root, "TESS")
    records: list[AudioRecord] = []

    for path in _iter_audio(root):
        parts = path.stem.split("_")
        if len(parts) < 3:
            continue

        emotion = parts[-1].lower()
        if emotion == "ps":
            emotion = "surprise"

        if emotion not in EMOTION_LABELS:
            continue

        records.append(AudioRecord(path=path, emotion=emotion, dataset="tess", speaker=parts[0]))

    return records


def index_savee(root: str | Path) -> list[AudioRecord]:
    root = _validate_root(root, "SAVEE")
    records: list[AudioRecord] = []

    for path in _iter_audio(root):
        parts = path.stem.split("_")
        if len(parts) < 2:
            continue

        speaker = parts[0]
        code = "".join(ch for ch in parts[1].lower() if ch.isalpha())
        emotion_key = code[:2] if code[:2] in SAVEE_EMOTIONS else code[:1]
        emotion = SAVEE_EMOTIONS.get(emotion_key)
        if emotion is None:
            continue

        records.append(AudioRecord(path=path, emotion=emotion, dataset="savee", speaker=speaker))

    return records


def build_metadata(
    *,
    ravdess: str | Path | None = None,
    cremad: str | Path | None = None,
    tess: str | Path | None = None,
    savee: str | Path | None = None,
) -> pd.DataFrame:
    records: list[AudioRecord] = []

    if ravdess is not None:
        records.extend(index_ravdess(ravdess))
    if cremad is not None:
        records.extend(index_cremad(cremad))
    if tess is not None:
        records.extend(index_tess(tess))
    if savee is not None:
        records.extend(index_savee(savee))

    if not records:
        raise ValueError("No supported audio files were found. Check dataset root paths.")

    metadata = pd.DataFrame(record.to_dict() for record in records)
    metadata = metadata[metadata["emotion"].isin(EMOTION_LABELS)].copy()
    metadata = metadata.sort_values(["dataset", "speaker", "path"]).reset_index(drop=True)
    return metadata


def save_metadata(metadata: pd.DataFrame, output: str | Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(output, index=False)
    return output


def _iter_audio(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.wav") if path.is_file())


def _validate_root(root: str | Path, dataset_name: str) -> Path:
    path = Path(root).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{dataset_name} root does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"{dataset_name} root is not a directory: {path}")
    return path
