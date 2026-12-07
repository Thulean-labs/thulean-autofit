"""Evaluation metrics for classification and regression tasks in Thulean Autofit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

TaskType = Literal["classification", "regression"]


@dataclass(frozen=True)
class MetricSpec:
    name: str
    task: TaskType
    higher_is_better: bool
    needs_proba: bool


METRICS: dict[str, MetricSpec] = {
    "roc_auc": MetricSpec("roc_auc", "classification", True, True),
    "pr_auc": MetricSpec("pr_auc", "classification", True, True),
    "log_loss": MetricSpec("log_loss", "classification", False, True),
    "accuracy": MetricSpec("accuracy", "classification", True, False),
    "balanced_accuracy": MetricSpec("balanced_accuracy", "classification", True, False),
    "f1": MetricSpec("f1", "classification", True, False),
    "f1_macro": MetricSpec("f1_macro", "classification", True, False),
    "rmse": MetricSpec("rmse", "regression", False, False),
    "mae": MetricSpec("mae", "regression", False, False),
    "r2": MetricSpec("r2", "regression", True, False),
}


def default_metric_for(task: TaskType, n_classes: int | None = None) -> str:
    if task == "regression":
        return "rmse"
    if n_classes is not None and n_classes == 2:
        return "roc_auc"
    return "log_loss"


def get_metric_spec(name: str) -> MetricSpec:
    key = name.strip().lower()
    if key not in METRICS:
        raise ValueError(f"Unknown metric {name!r}; expected one of {sorted(METRICS)}")
    return METRICS[key]


def is_better(candidate: float, incumbent: float, metric_name: str) -> bool:
    spec = get_metric_spec(metric_name)
    return candidate > incumbent if spec.higher_is_better else candidate < incumbent


def _clip_probs(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    row_sums = p.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)
    return p / row_sums


def score_predictions(
    metric_name: str,
    y_true: np.ndarray,
    preds_or_probs: np.ndarray,
    *,
    classes: list[object] | None = None,
    threshold: float | None = None,
) -> float:
    """Compute scalar evaluation metric on OOF or holdout predictions."""
    spec = get_metric_spec(metric_name)
    y_arr = np.asarray(y_true)

    if spec.task == "regression":
        y_f = y_arr.astype(np.float64)
        p_f = np.asarray(preds_or_probs, dtype=np.float64).reshape(-1)
        if spec.name == "rmse":
            return float(root_mean_squared_error(y_f, p_f))
        if spec.name == "mae":
            return float(mean_absolute_error(y_f, p_f))
        if spec.name == "r2":
            return float(r2_score(y_f, p_f))
        raise ValueError(f"Unsupported regression metric: {spec.name}")

    # Classification: preds_or_probs is a 2D probability matrix aligned with `classes`
    probs = _clip_probs(np.asarray(preds_or_probs, dtype=np.float64))
    n_classes = probs.shape[1]
    if classes is None:
        class_list = sorted({v for v in y_arr.tolist()})
    else:
        class_list = list(classes)
    class_to_idx = {str(c): idx for idx, c in enumerate(class_list)}
    y_idx = np.array([class_to_idx[str(v)] for v in y_arr.tolist()], dtype=np.int64)

    if spec.name == "log_loss":
        return float(log_loss(y_idx, probs, labels=list(range(n_classes))))
    if spec.name == "roc_auc":
        if n_classes == 2:
            return float(roc_auc_score(y_idx, probs[:, 1]))
        return float(roc_auc_score(y_idx, probs, multi_class="ovr", average="macro", labels=list(range(n_classes))))
    if spec.name == "pr_auc":
        if n_classes == 2:
            return float(average_precision_score(y_idx, probs[:, 1]))
        y_oh = np.eye(n_classes, dtype=np.float64)[y_idx]
        return float(average_precision_score(y_oh, probs, average="macro"))

    if n_classes == 2 and threshold is not None:
        pred_idx = (probs[:, 1] >= float(threshold)).astype(np.int64)
    else:
        pred_idx = np.argmax(probs, axis=1)

    if spec.name == "accuracy":
        return float(accuracy_score(y_idx, pred_idx))
    if spec.name == "balanced_accuracy":
        return float(balanced_accuracy_score(y_idx, pred_idx))
    if spec.name == "f1":
        avg = "binary" if n_classes == 2 else "macro"
        return float(f1_score(y_idx, pred_idx, average=avg, zero_division=0))
    if spec.name == "f1_macro":
        return float(f1_score(y_idx, pred_idx, average="macro", zero_division=0))

    raise ValueError(f"Unsupported classification metric: {spec.name}")
