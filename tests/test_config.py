from speech_emotion_recognition.config import EMOTION_LABELS, FeatureConfig


def test_emotion_labels_are_unique() -> None:
    assert len(EMOTION_LABELS) == len(set(EMOTION_LABELS))
    assert EMOTION_LABELS == tuple(sorted(EMOTION_LABELS))


def test_feature_config_expected_samples() -> None:
    config = FeatureConfig(sample_rate=16_000, duration=2.5)
    assert config.expected_samples == 40_000
