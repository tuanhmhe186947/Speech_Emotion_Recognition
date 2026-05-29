from pathlib import Path

import pytest

from speech_emotion_recognition.data import (
    build_metadata,
    index_cremad,
    index_ravdess,
    index_savee,
    index_tess,
)


def test_dataset_indexers_parse_supported_filenames(tmp_path: Path) -> None:
    ravdess = tmp_path / "ravdess"
    cremad = tmp_path / "cremad"
    tess = tmp_path / "tess"
    savee = tmp_path / "savee"

    _touch(ravdess / "Actor_01" / "03-01-05-01-02-01-01.wav")
    _touch(cremad / "1001_DFA_ANG_XX.wav")
    _touch(tess / "OAF_angry" / "OAF_back_ps.wav")
    _touch(savee / "AudioData" / "DC" / "DC_sa01.wav")

    assert index_ravdess(ravdess)[0].emotion == "angry"
    assert index_cremad(cremad)[0].emotion == "angry"
    assert index_tess(tess)[0].emotion == "surprise"
    assert index_savee(savee)[0].emotion == "sad"

    metadata = build_metadata(ravdess=ravdess, cremad=cremad, tess=tess, savee=savee)
    assert set(metadata["dataset"]) == {"ravdess", "cremad", "tess", "savee"}
    assert set(metadata["emotion"]) == {"angry", "sad", "surprise"}


def test_missing_dataset_root_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        index_ravdess(tmp_path / "missing")


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
