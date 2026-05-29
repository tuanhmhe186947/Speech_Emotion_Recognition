from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import joblib
import numpy as np

from speech_emotion_recognition.config import FeatureConfig
from speech_emotion_recognition.features import extract_file_features


def predict_file(
    *,
    audio_path: str | Path,
    model_path: str | Path,
    preprocessor_path: str | Path,
    top_k: int = 3,
) -> list[dict[str, float | str]]:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for prediction. Install with: pip install -e .[training]"
        ) from exc

    model = tf.keras.models.load_model(model_path)
    preprocessor = joblib.load(preprocessor_path)
    labels = list(preprocessor["labels"])
    scaler = preprocessor["scaler"]
    feature_config = _feature_config_from_payload(preprocessor.get("feature_config", {}))

    features = extract_file_features(audio_path, feature_config, augment=False)
    features = scaler.transform(features)[..., np.newaxis]
    probabilities = model.predict(features, verbose=0)[0]

    top_indices = np.argsort(probabilities)[::-1][:top_k]
    return [
        {"label": labels[index], "probability": float(probabilities[index])}
        for index in top_indices
    ]


def _feature_config_from_payload(payload: dict[str, object]) -> FeatureConfig:
    valid_fields = {field.name for field in fields(FeatureConfig)}
    values = {key: value for key, value in payload.items() if key in valid_fields}
    return FeatureConfig(**values)
