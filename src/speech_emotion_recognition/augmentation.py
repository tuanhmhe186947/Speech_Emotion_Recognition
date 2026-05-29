from __future__ import annotations

import numpy as np


def add_noise(
    data: np.ndarray,
    *,
    noise_factor: float = 0.035,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    amplitude = noise_factor * rng.uniform() * float(np.max(np.abs(data)))
    noise = amplitude * rng.normal(size=data.shape[0])
    return (data + noise).astype(np.float32)


def pitch_shift(data: np.ndarray, sampling_rate: int, *, n_steps: float = 0.7) -> np.ndarray:
    import librosa

    shifted = librosa.effects.pitch_shift(data, sr=sampling_rate, n_steps=n_steps)
    return shifted.astype(np.float32)
