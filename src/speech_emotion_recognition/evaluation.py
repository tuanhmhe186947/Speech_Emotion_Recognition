from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


def save_json(payload: dict[str, Any], output: str | Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return output


def save_history(history: dict[str, list[float]], output: str | Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output, index=False)
    return output


def save_classification_outputs(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    output_dir: str | Path,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    report_path = output_dir / "classification_report.csv"
    pd.DataFrame(report).transpose().to_csv(report_path)

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    matrix_path = output_dir / "confusion_matrix.csv"
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(matrix_path)

    return {"classification_report": report_path, "confusion_matrix": matrix_path}
