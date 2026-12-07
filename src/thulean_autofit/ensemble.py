"""Out-of-fold Caruana ensemble selection and post-processing."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize_scalar

from .metrics import TaskType, get_metric_spec, is_better, score_predictions

PostprocessMode = Literal["auto", "none", "temperature", "threshold"]


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to a probability matrix in log-probability space."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    log_p = np.log(p) / max(float(temperature), 1e-3)
    log_p -= log_p.max(axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / exp_p.sum(axis=1, keepdims=True)


def blend_predictions(
    preds_by_id: dict[str, np.ndarray],
    weights: dict[str, float],
    *,
    task: TaskType,
    log_pool: bool = True,
) -> np.ndarray:
    """Combine multiple experiment predictions according to simplex weights."""
    active = [(eid, float(w)) for eid, w in weights.items() if float(w) > 0]
    if not active:
        raise ValueError("Ensemble weights must contain at least one positive entry")
    total_w = sum(w for _, w in active)
    norm = [(eid, w / total_w) for eid, w in active]

    if task == "regression" or not log_pool:
        acc = np.zeros_like(np.asarray(preds_by_id[norm[0][0]], dtype=np.float64))
        for eid, w in norm:
            acc += w * np.asarray(preds_by_id[eid], dtype=np.float64)
        return acc

    # Log-linear pooling for classification probabilities (matches TabArena calibration).
    acc = np.zeros_like(np.asarray(preds_by_id[norm[0][0]], dtype=np.float64))
    for eid, w in norm:
        p = np.clip(np.asarray(preds_by_id[eid], dtype=np.float64), 1e-7, 1.0 - 1e-7)
        acc += w * np.log(p)
    acc -= acc.max(axis=1, keepdims=True)
    exp_p = np.exp(acc)
    return exp_p / exp_p.sum(axis=1, keepdims=True)


def fit_caruana_ensemble(
    oof_by_id: dict[str, np.ndarray],
    y_true: np.ndarray,
    *,
    metric_name: str,
    task: TaskType,
    classes: list[object] | None = None,
    n_steps: int = 50,
    max_models: int = 8,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Greedy Caruana ensemble selection with replacement on locked out-of-fold predictions."""
    if not oof_by_id:
        raise ValueError("No candidate experiments available for ensembling")

    mask = np.ones(len(y_true), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    y_eval = np.asarray(y_true)[mask]
    cands = {eid: np.asarray(arr, dtype=np.float64)[mask] for eid, arr in oof_by_id.items()}

    # Score individual candidates and rank best-first
    single_scores: dict[str, float] = {
        eid: score_predictions(metric_name, y_eval, arr, classes=classes)
        for eid, arr in cands.items()
    }
    spec = get_metric_spec(metric_name)
    ranked = sorted(
        single_scores.items(),
        key=lambda kv: kv[1],
        reverse=spec.higher_is_better,
    )
    pool_ids = [eid for eid, _ in ranked[: max(1, max_models * 2)]]

    best_single_id, best_single_score = ranked[0]
    counts: dict[str, int] = {best_single_id: 1}
    best_counts = dict(counts)
    best_score = best_single_score

    for _step in range(1, max(1, n_steps)):
        step_best_id: str | None = None
        step_best_score: float | None = None
        for eid in pool_ids:
            if eid not in counts and len(counts) >= max_models:
                continue
            trial_counts = dict(counts)
            trial_counts[eid] = trial_counts.get(eid, 0) + 1
            trial_weights = {k: float(v) for k, v in trial_counts.items()}
            blended = blend_predictions(cands, trial_weights, task=task)
            sc = score_predictions(metric_name, y_eval, blended, classes=classes)
            if step_best_score is None or is_better(sc, step_best_score, metric_name):
                step_best_score = sc
                step_best_id = eid
        if step_best_id is None or step_best_score is None:
            break
        counts[step_best_id] = counts.get(step_best_id, 0) + 1
        if is_better(step_best_score, best_score, metric_name):
            best_score = step_best_score
            best_counts = dict(counts)

    total = float(sum(best_counts.values()))
    weights = {k: round(v / total, 6) for k, v in sorted(best_counts.items(), key=lambda kv: -kv[1])}
    # Re-normalize after rounding
    w_sum = sum(weights.values())
    weights = {k: v / w_sum for k, v in weights.items()}

    blended_full = blend_predictions(oof_by_id, weights, task=task)
    final_score = score_predictions(metric_name, y_eval, blended_full[mask], classes=classes)
    return {
        "weights": weights,
        "oof_score": float(final_score),
        "best_single_id": best_single_id,
        "best_single_score": float(best_single_score),
        "blended_oof": blended_full,
    }


def fit_postprocessing(
    oof_preds: np.ndarray,
    y_true: np.ndarray,
    *,
    metric_name: str,
    task: TaskType,
    classes: list[object] | None = None,
    mode: PostprocessMode = "auto",
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit optional temperature scaling (log_loss) or binary decision threshold (f1/accuracy)."""
    mask = np.ones(len(y_true), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    y_eval = np.asarray(y_true)[mask]
    p_eval = np.asarray(oof_preds, dtype=np.float64)[mask]
    base_score = score_predictions(metric_name, y_eval, p_eval, classes=classes)

    if task != "classification" or mode == "none":
        return {"kind": "none", "score": float(base_score)}

    n_classes = p_eval.shape[1]
    resolved = mode
    if resolved == "auto":
        if metric_name == "log_loss":
            resolved = "temperature"
        elif n_classes == 2 and metric_name in {"f1", "accuracy", "balanced_accuracy"}:
            resolved = "threshold"
        else:
            return {"kind": "none", "score": float(base_score)}

    if resolved == "temperature":
        res = minimize_scalar(
            lambda t: score_predictions(
                metric_name, y_eval, apply_temperature(p_eval, t), classes=classes
            ),
            bounds=(0.25, 4.0),
            method="bounded",
        )
        t_opt = float(res.x)
        new_score = score_predictions(
            metric_name, y_eval, apply_temperature(p_eval, t_opt), classes=classes
        )
        if is_better(new_score, base_score, metric_name):
            return {"kind": "temperature", "temperature": round(t_opt, 4), "score": float(new_score)}
        return {"kind": "none", "score": float(base_score)}

    if resolved == "threshold" and n_classes == 2:
        best_th = 0.5
        best_sc = base_score
        for th in np.linspace(0.05, 0.95, 181):
            sc = score_predictions(metric_name, y_eval, p_eval, classes=classes, threshold=float(th))
            if is_better(sc, best_sc, metric_name):
                best_sc = sc
                best_th = float(th)
        if is_better(best_sc, base_score, metric_name):
            return {"kind": "threshold", "threshold": round(best_th, 4), "score": float(best_sc)}
        return {"kind": "none", "score": float(base_score)}

    return {"kind": "none", "score": float(base_score)}
