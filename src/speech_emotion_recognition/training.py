from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from speech_emotion_recognition.config import EMOTION_LABELS, FeatureConfig, TrainingConfig
from speech_emotion_recognition.evaluation import (
    save_classification_outputs,
    save_history,
    save_json,
)
from speech_emotion_recognition.features import extract_file_features
from speech_emotion_recognition.model import build_cnn_model


def train_from_metadata(
    metadata_path: str | Path,
    output_dir: str | Path,
    *,
    feature_config: FeatureConfig | None = None,
    training_config: TrainingConfig | None = None,
) -> dict[str, Path]:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for training. Install with: pip install -e .[training]"
        ) from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_config = feature_config or FeatureConfig()
    training_config = training_config or TrainingConfig()

    metadata = _read_metadata(metadata_path)
    train_df, validation_df, test_df = split_metadata(
        metadata,
        validation_size=training_config.validation_size,
        test_size=training_config.test_size,
        random_state=training_config.random_state,
    )
    _save_splits(train_df, validation_df, test_df, output_dir / "splits")

    rng = np.random.default_rng(training_config.random_state)
    x_train, y_train_labels = _extract_split(
        train_df,
        feature_config,
        augment=training_config.augment_train,
        rng=rng,
        split_name="train",
    )
    x_validation, y_validation_labels = _extract_split(
        validation_df,
        feature_config,
        augment=False,
        rng=rng,
        split_name="validation",
    )
    x_test, y_test_labels = _extract_split(
        test_df,
        feature_config,
        augment=False,
        rng=rng,
        split_name="test",
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_validation = scaler.transform(x_validation)
    x_test = scaler.transform(x_test)

    labels = list(EMOTION_LABELS)
    y_train = _one_hot(_encode_labels(y_train_labels, labels), len(labels))
    y_validation = _one_hot(_encode_labels(y_validation_labels, labels), len(labels))
    y_test = _one_hot(_encode_labels(y_test_labels, labels), len(labels))

    x_train_cnn = x_train[..., np.newaxis]
    x_validation_cnn = x_validation[..., np.newaxis]
    x_test_cnn = x_test[..., np.newaxis]

    tf.keras.utils.set_random_seed(training_config.random_state)
    model = build_cnn_model(
        input_shape=(x_train_cnn.shape[1], 1),
        num_classes=len(labels),
        learning_rate=training_config.learning_rate,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=training_config.patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        x_train_cnn,
        y_train,
        validation_data=(x_validation_cnn, y_validation),
        epochs=training_config.epochs,
        batch_size=training_config.batch_size,
        callbacks=callbacks,
    )

    final_model_path = output_dir / "final_model.keras"
    model.save(final_model_path)

    test_loss, test_accuracy = model.evaluate(x_test_cnn, y_test, verbose=0)
    predicted_probabilities = model.predict(x_test_cnn, verbose=0)
    y_pred = np.argmax(predicted_probabilities, axis=1)
    y_true = np.argmax(y_test, axis=1)

    save_classification_outputs(
        y_true=y_true,
        y_pred=y_pred,
        labels=labels,
        output_dir=output_dir,
    )
    save_history(history.history, output_dir / "history.csv")
    save_json(
        {
            "test_accuracy": float(test_accuracy),
            "test_loss": float(test_loss),
            "labels": labels,
            "feature_config": asdict(feature_config),
            "training_config": asdict(training_config),
            "samples": {
                "train_files": int(len(train_df)),
                "validation_files": int(len(validation_df)),
                "test_files": int(len(test_df)),
                "train_feature_rows": int(x_train.shape[0]),
                "validation_feature_rows": int(x_validation.shape[0]),
                "test_feature_rows": int(x_test.shape[0]),
            },
        },
        output_dir / "metrics.json",
    )

    preprocessor_path = output_dir / "preprocessor.joblib"
    joblib.dump(
        {
            "scaler": scaler,
            "labels": labels,
            "feature_config": asdict(feature_config),
        },
        preprocessor_path,
    )

    return {
        "best_model": output_dir / "best_model.keras",
        "final_model": final_model_path,
        "preprocessor": preprocessor_path,
        "metrics": output_dir / "metrics.json",
    }


def split_metadata(
    metadata: pd.DataFrame,
    *,
    validation_size: float,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")
    if validation_size + test_size >= 1:
        raise ValueError("validation_size + test_size must be less than 1.")

    train_validation_df, test_df = train_test_split(
        metadata,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
        stratify=_stratify_or_none(metadata),
    )

    relative_validation_size = validation_size / (1.0 - test_size)
    train_df, validation_df = train_test_split(
        train_validation_df,
        test_size=relative_validation_size,
        random_state=random_state,
        shuffle=True,
        stratify=_stratify_or_none(train_validation_df),
    )

    return (
        train_df.reset_index(drop=True),
        validation_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def _read_metadata(metadata_path: str | Path) -> pd.DataFrame:
    metadata = pd.read_csv(metadata_path)
    required_columns = {"path", "emotion", "dataset"}
    missing = required_columns.difference(metadata.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")

    metadata = metadata.copy()
    metadata["path"] = metadata["path"].map(str)
    metadata["emotion"] = metadata["emotion"].str.lower()
    unknown_labels = sorted(set(metadata["emotion"]).difference(EMOTION_LABELS))
    if unknown_labels:
        raise ValueError(f"Metadata contains unsupported labels: {unknown_labels}")

    return metadata


def _save_splits(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train.csv", index=False)
    validation_df.to_csv(output_dir / "validation.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)


def _extract_split(
    split: pd.DataFrame,
    feature_config: FeatureConfig,
    *,
    augment: bool,
    rng: np.random.Generator,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[str] = []

    for row in tqdm(split.itertuples(index=False), total=len(split), desc=f"features:{split_name}"):
        file_features = extract_file_features(
            row.path,
            feature_config,
            augment=augment,
            rng=rng,
        )
        features.append(file_features)
        labels.extend([row.emotion] * file_features.shape[0])

    if not features:
        raise ValueError(f"The {split_name} split is empty.")

    return np.vstack(features), np.asarray(labels)


def _stratify_or_none(metadata: pd.DataFrame) -> pd.Series | None:
    counts = metadata["emotion"].value_counts()
    if counts.empty or counts.min() < 2:
        return None
    return metadata["emotion"]


def _encode_labels(labels: np.ndarray, class_names: list[str]) -> np.ndarray:
    label_to_index = {label: index for index, label in enumerate(class_names)}
    return np.asarray([label_to_index[label] for label in labels], dtype=np.int64)


def _one_hot(label_indices: np.ndarray, num_classes: int) -> np.ndarray:
    return np.eye(num_classes, dtype=np.float32)[label_indices]
