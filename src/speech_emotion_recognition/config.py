from __future__ import annotations

from dataclasses import dataclass

EMOTION_LABELS: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 22_050
    duration: float = 2.5
    offset: float = 0.6
    frame_length: int = 2_048
    hop_length: int = 512
    n_mfcc: int = 20

    @property
    def expected_samples(self) -> int:
        return int(round(self.sample_rate * self.duration))


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 64
    epochs: int = 50
    validation_size: float = 0.1
    test_size: float = 0.2
    random_state: int = 42
    patience: int = 5
    learning_rate: float = 1e-3
    augment_train: bool = True
