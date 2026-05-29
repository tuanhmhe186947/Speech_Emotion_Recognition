from __future__ import annotations

from pathlib import Path

import numpy as np

from speech_emotion_recognition.augmentation import add_noise, pitch_shift
from speech_emotion_recognition.config import FeatureConfig

DEFAULT_FEATURE_CONFIG = FeatureConfig()


def load_audio(
    path: str | Path,
    config: FeatureConfig | None = None,
) -> tuple[np.ndarray, int]:
    import librosa

    config = config or DEFAULT_FEATURE_CONFIG
    data, sampling_rate = librosa.load(
        path,
        sr=config.sample_rate,
        mono=True,
        duration=config.duration,
        offset=config.offset,
    )
    data = _fix_length(data.astype(np.float32), config.expected_samples)
    return data, sampling_rate


def extract_features(
    data: np.ndarray,
    sampling_rate: int,
    config: FeatureConfig | None = None,
) -> np.ndarray:
    import librosa

    config = config or DEFAULT_FEATURE_CONFIG
    zcr = librosa.feature.zero_crossing_rate(
        data,
        frame_length=config.frame_length,
        hop_length=config.hop_length,
    )
    rms = librosa.feature.rms(
        y=data,
        frame_length=config.frame_length,
        hop_length=config.hop_length,
    )
    mfcc = librosa.feature.mfcc(
        y=data,
        sr=sampling_rate,
        n_mfcc=config.n_mfcc,
        n_fft=config.frame_length,
        hop_length=config.hop_length,
    )

    return np.concatenate([zcr.ravel(), rms.ravel(), mfcc.T.ravel()]).astype(np.float32)


def extract_file_features(
    path: str | Path,
    config: FeatureConfig | None = None,
    *,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    config = config or DEFAULT_FEATURE_CONFIG
    data, sampling_rate = load_audio(path, config)
    variants = [data]

    if augment:
        noised = add_noise(data, rng=rng)
        pitched = pitch_shift(data, sampling_rate)
        pitched_noised = add_noise(pitched, rng=rng)
        variants.extend([noised, pitched, pitched_noised])

    features = [extract_features(variant, sampling_rate, config) for variant in variants]
    return np.vstack(features)


def _fix_length(data: np.ndarray, expected_samples: int) -> np.ndarray:
    if data.shape[0] == expected_samples:
        return data
    if data.shape[0] > expected_samples:
        return data[:expected_samples]

    padded = np.zeros(expected_samples, dtype=np.float32)
    padded[: data.shape[0]] = data
    return padded
