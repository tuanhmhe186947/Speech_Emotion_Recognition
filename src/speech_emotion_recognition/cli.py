from __future__ import annotations

import argparse
import json
from pathlib import Path

from speech_emotion_recognition.config import TrainingConfig
from speech_emotion_recognition.data import build_metadata, save_metadata
from speech_emotion_recognition.predict import predict_file
from speech_emotion_recognition.training import train_from_metadata


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    args.func(args)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ser",
        description="Speech emotion recognition research pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Build metadata from raw datasets.")
    index_parser.add_argument("--ravdess", type=Path, default=None)
    index_parser.add_argument("--cremad", type=Path, default=None)
    index_parser.add_argument("--tess", type=Path, default=None)
    index_parser.add_argument("--savee", type=Path, default=None)
    index_parser.add_argument("--output", type=Path, default=Path("data/processed/metadata.csv"))
    index_parser.set_defaults(func=_index_command)

    train_parser = subparsers.add_parser("train", help="Train a CNN from metadata.")
    train_parser.add_argument("--metadata", type=Path, required=True)
    train_parser.add_argument("--output-dir", type=Path, default=Path("models/baseline-cnn"))
    train_parser.add_argument("--epochs", type=int, default=50)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--validation-size", type=float, default=0.1)
    train_parser.add_argument("--test-size", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--patience", type=int, default=5)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--no-augment", action="store_true")
    train_parser.set_defaults(func=_train_command)

    predict_parser = subparsers.add_parser("predict", help="Predict emotion for one audio file.")
    predict_parser.add_argument("--audio", type=Path, required=True)
    predict_parser.add_argument("--model", type=Path, required=True)
    predict_parser.add_argument("--preprocessor", type=Path, required=True)
    predict_parser.add_argument("--top-k", type=int, default=3)
    predict_parser.set_defaults(func=_predict_command)

    return parser


def _index_command(args: argparse.Namespace) -> None:
    metadata = build_metadata(
        ravdess=args.ravdess,
        cremad=args.cremad,
        tess=args.tess,
        savee=args.savee,
    )
    output = save_metadata(metadata, args.output)
    print(f"Wrote {len(metadata)} rows to {output}")
    print(metadata["emotion"].value_counts().sort_index().to_string())


def _train_command(args: argparse.Namespace) -> None:
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_size=args.validation_size,
        test_size=args.test_size,
        random_state=args.seed,
        patience=args.patience,
        learning_rate=args.learning_rate,
        augment_train=not args.no_augment,
    )
    artifacts = train_from_metadata(
        metadata_path=args.metadata,
        output_dir=args.output_dir,
        training_config=training_config,
    )
    for name, path in artifacts.items():
        print(f"{name}: {path}")


def _predict_command(args: argparse.Namespace) -> None:
    predictions = predict_file(
        audio_path=args.audio,
        model_path=args.model,
        preprocessor_path=args.preprocessor,
        top_k=args.top_k,
    )
    print(json.dumps(predictions, indent=2))
