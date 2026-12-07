"""Locked-CV Autofit session manager, leak-proof experiment runner, and prediction refitter."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from thulean import ThuleanClassifier, ThuleanRegressor

from .ensemble import (
    PostprocessMode,
    apply_temperature,
    blend_predictions,
    fit_caruana_ensemble,
    fit_postprocessing,
)
from .metrics import TaskType, default_metric_for, get_metric_spec, score_predictions
from .report import build_report
from .splits import CVStrategy, audit_dataset, build_locked_splits, infer_task, load_dataframe

EstimatorFactory = Callable[[TaskType, str, int | None, int], Any]


def default_estimator_factory(
    task: TaskType,
    preset: str,
    members: int | None,
    seed: int,
) -> Any:
    cls = ThuleanClassifier if task == "classification" else ThuleanRegressor
    kwargs: dict[str, Any] = {
        "seed": seed,
        "cache_context": False,  # Stateless CV folds keep server storage clean
        "timeout": 180.0,
    }
    if members is not None:
        kwargs["members"] = int(members)
    else:
        kwargs["preset"] = preset
    return cls(**kwargs)


def _load_experiment_module(script_path: Path):
    spec = importlib.util.spec_from_file_location(f"autofit_exp_{script_path.stem}", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import experiment script: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _apply_experiment_fold(
    mod: Any | None,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eval: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, Callable[[np.ndarray], np.ndarray] | None]:
    """Run leak-free fold transformation: fit ONLY on (X_train, y_train), transform X_eval."""
    inv_target: Callable[[np.ndarray], np.ndarray] | None = None
    y_fit = y_train

    if mod is None:
        return X_train.copy(), X_eval.copy(), y_fit, None

    if hasattr(mod, "transform_target") and hasattr(mod, "inverse_transform_target"):
        y_fit = np.asarray(mod.transform_target(y_train))
        inv_target = mod.inverse_transform_target

    if hasattr(mod, "transform_fold"):
        Xt, Xe = mod.transform_fold(X_train.copy(), y_fit, X_eval.copy())
        return pd.DataFrame(Xt), pd.DataFrame(Xe), y_fit, inv_target

    if hasattr(mod, "build_pipeline"):
        pipe = clone(mod.build_pipeline())
        Xt = pipe.fit_transform(X_train.copy(), y_fit)
        Xe = pipe.transform(X_eval.copy())
        return pd.DataFrame(Xt), pd.DataFrame(Xe), y_fit, inv_target

    raise ValueError(
        "Experiment script must define either `transform_fold(X_train, y_train, X_val)` "
        "or `build_pipeline()` returning an sklearn-compatible transformer."
    )


def _align_proba(probs: np.ndarray, model_classes: Any, global_classes: list[str]) -> np.ndarray:
    """Align fold-predicted probabilities to the session's canonical class ordering."""
    out = np.zeros((len(probs), len(global_classes)), dtype=np.float64)
    g_idx = {str(c): i for i, c in enumerate(global_classes)}
    for j, c in enumerate(list(model_classes)):
        idx = g_idx.get(str(c))
        if idx is not None:
            out[:, idx] = probs[:, j]
    row_sums = out.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)
    return out / row_sums


def init_session(
    dataset_path: str | Path,
    *,
    target: str,
    sessions_root: str | Path = "autofit_runs",
    task: str = "auto",
    metric: str = "auto",
    cv_strategy: CVStrategy = "auto",
    n_folds: int = 5,
    group_col: str | None = None,
    time_col: str | None = None,
    drop_columns: list[str] | None = None,
    seed: int = 42,
    session_name: str | None = None,
    run_baseline: bool = True,
    baseline_preset: str = "balanced",
    estimator_factory: EstimatorFactory = default_estimator_factory,
) -> dict[str, Any]:
    """Create a locked-CV Autofit session directory and optionally run the plain Thulean baseline."""
    raw_df = load_dataframe(dataset_path)
    if target not in raw_df.columns:
        raise ValueError(f"Target {target!r} not in dataset columns")

    df = raw_df.dropna(subset=[target]).reset_index(drop=True)
    resolved_task: TaskType = infer_task(df[target]) if task == "auto" else task  # type: ignore[assignment]
    if resolved_task not in {"classification", "regression"}:
        raise ValueError(f"Invalid task {task!r}")

    audit = audit_dataset(df, target=target, task=resolved_task, drop_columns=drop_columns)
    n_classes = audit["target"].get("n_classes") if resolved_task == "classification" else None
    resolved_metric = default_metric_for(resolved_task, n_classes) if metric == "auto" else metric.lower()
    spec = get_metric_spec(resolved_metric)
    if spec.task != resolved_task:
        raise ValueError(f"Metric {resolved_metric!r} is for {spec.task}, not {resolved_task}")

    splits = build_locked_splits(
        df,
        target=target,
        task=resolved_task,
        strategy=cv_strategy,
        n_folds=n_folds,
        group_col=group_col,
        time_col=time_col,
        seed=seed,
    )

    classes: list[str] | None = (
        sorted(df[target].astype(str).unique().tolist()) if resolved_task == "classification" else None
    )

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    stem = session_name or Path(dataset_path).stem
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:32]
    session_id = f"{safe_stem}-{stamp}"
    session_dir = Path(sessions_root).expanduser().resolve() / session_id
    (session_dir / "experiments").mkdir(parents=True, exist_ok=True)

    # Save cleaned training snapshot & immutable locked folds
    df.to_parquet(session_dir / "train_snapshot.parquet", index=False)
    (session_dir / "splits.json").write_text(json.dumps(splits, indent=2) + "\n")

    manifest = {
        "session_id": session_id,
        "created_at": datetime.now(UTC).isoformat(),
        "dataset_path": str(Path(dataset_path).expanduser().resolve()),
        "target": target,
        "task": resolved_task,
        "metric": resolved_metric,
        "higher_is_better": spec.higher_is_better,
        "classes": classes,
        "feature_columns": audit["feature_columns"],
        "dropped_columns": audit["dropped_columns"],
        "cv": {
            "strategy": splits["strategy"],
            "n_folds": splits["n_folds"],
            "seed": seed,
            "group_col": group_col,
            "time_col": time_col,
        },
        "audit": audit,
    }
    (session_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (session_dir / "leaderboard.json").write_text("[]\n")

    baseline_record = None
    if run_baseline:
        baseline_record = run_experiment(
            session_dir,
            name="exp_000_baseline",
            script_path=None,
            hypothesis=f"Plain Thulean baseline ({baseline_preset}) on raw features with locked {splits['strategy']} CV.",
            preset=baseline_preset,
            estimator_factory=estimator_factory,
        )
    else:
        build_report(session_dir)

    return {
        "session_id": session_id,
        "session_dir": str(session_dir),
        "manifest": manifest,
        "baseline": baseline_record,
    }


def _experiment_seed(session_id: str, exp_name: str) -> int:
    """Fresh deterministic seed per experiment (shared across folds of that experiment)."""
    digest = hashlib.sha256(f"{session_id}:{exp_name}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


def run_experiment(
    session_dir: str | Path,
    *,
    name: str,
    script_path: str | Path | None = None,
    hypothesis: str = "",
    preset: str = "balanced",
    members: int | None = None,
    estimator_factory: EstimatorFactory = default_estimator_factory,
) -> dict[str, Any]:
    """Run one leak-free CV experiment on the session's locked folds and update leaderboard + report."""
    sdir = Path(session_dir).expanduser().resolve()
    manifest = json.loads((sdir / "manifest.json").read_text())
    splits = json.loads((sdir / "splits.json").read_text())
    df = pd.read_parquet(sdir / "train_snapshot.parquet")

    target = manifest["target"]
    task: TaskType = manifest["task"]
    metric = manifest["metric"]
    classes: list[str] | None = manifest["classes"]
    feature_cols: list[str] = manifest["feature_columns"]

    X_full = df[feature_cols].copy()
    y_full = df[target].to_numpy()
    if task == "classification":
        y_full = df[target].astype(str).to_numpy()
    else:
        y_full = pd.to_numeric(df[target], errors="raise").to_numpy(dtype=np.float64)

    exp_dir = sdir / "experiments" / name
    exp_dir.mkdir(parents=True, exist_ok=True)
    saved_script: str | None = None
    mod = None
    if script_path is not None:
        src = Path(script_path).expanduser().resolve()
        dst = exp_dir / "pipeline.py"
        if src != dst:
            shutil.copy2(src, dst)
        saved_script = str(dst)
        mod = _load_experiment_module(dst)

    seed = _experiment_seed(manifest["session_id"], name)
    n_rows = len(df)
    if task == "classification":
        assert classes is not None
        oof = np.full((n_rows, len(classes)), np.nan, dtype=np.float64)
    else:
        oof = np.full(n_rows, np.nan, dtype=np.float64)

    fold_scores: list[float] = []
    n_out_features = len(feature_cols)
    t0 = time.perf_counter()

    for fold in splits["folds"]:
        tr_idx = np.asarray(fold["train"], dtype=np.int64)
        va_idx = np.asarray(fold["val"], dtype=np.int64)
        X_tr, X_va, y_tr_fit, inv_target = _apply_experiment_fold(
            mod, X_full.iloc[tr_idx], y_full[tr_idx], X_full.iloc[va_idx]
        )
        n_out_features = int(X_va.shape[1])

        est = estimator_factory(task, preset, members, seed)
        est.fit(X_tr, y_tr_fit)
        if task == "classification":
            assert classes is not None
            raw_probs = np.asarray(est.predict_proba(X_va), dtype=np.float64)
            aligned = _align_proba(raw_probs, est.classes_, classes)
            oof[va_idx] = aligned
            f_score = score_predictions(metric, y_full[va_idx], aligned, classes=classes)
        else:
            raw_preds = np.asarray(est.predict(X_va), dtype=np.float64).reshape(-1)
            if inv_target is not None:
                raw_preds = np.asarray(inv_target(raw_preds), dtype=np.float64).reshape(-1)
            oof[va_idx] = raw_preds
            f_score = score_predictions(metric, y_full[va_idx], raw_preds)
        fold_scores.append(float(f_score))

    elapsed = time.perf_counter() - t0
    valid_mask = ~np.isnan(oof).any(axis=1) if oof.ndim == 2 else ~np.isnan(oof)
    cv_score = score_predictions(metric, y_full[valid_mask], oof[valid_mask], classes=classes)

    np.save(exp_dir / "oof.npy", oof)
    record = {
        "id": name,
        "created_at": datetime.now(UTC).isoformat(),
        "hypothesis": hypothesis,
        "script_path": saved_script,
        "preset": None if members is not None else preset,
        "members": members,
        "seed": seed,
        "n_features_out": n_out_features,
        "cv_score": float(cv_score),
        "fold_scores": fold_scores,
        "fold_std": float(np.std(fold_scores)),
        "elapsed_seconds": round(elapsed, 2),
    }
    (exp_dir / "meta.json").write_text(json.dumps(record, indent=2) + "\n")

    lb_path = sdir / "leaderboard.json"
    lb: list[dict[str, Any]] = json.loads(lb_path.read_text()) if lb_path.is_file() else []
    lb = [e for e in lb if e["id"] != name]
    lb.append(record)
    lb_path.write_text(json.dumps(lb, indent=2) + "\n")

    build_report(sdir)
    return record


def build_session_ensemble(
    session_dir: str | Path,
    *,
    postprocess: PostprocessMode = "auto",
    max_models: int = 8,
    include_ids: list[str] | None = None,
    exclude_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Fit Caruana OOF ensemble + optional post-processing over completed session experiments."""
    sdir = Path(session_dir).expanduser().resolve()
    manifest = json.loads((sdir / "manifest.json").read_text())
    lb: list[dict[str, Any]] = json.loads((sdir / "leaderboard.json").read_text())
    df = pd.read_parquet(sdir / "train_snapshot.parquet")

    task: TaskType = manifest["task"]
    metric = manifest["metric"]
    classes: list[str] | None = manifest["classes"]
    target = manifest["target"]
    y_full = (
        df[target].astype(str).to_numpy()
        if task == "classification"
        else pd.to_numeric(df[target], errors="raise").to_numpy(dtype=np.float64)
    )

    excl = set(exclude_ids or [])
    incl = set(include_ids) if include_ids else None
    oof_by_id: dict[str, np.ndarray] = {}
    for e in lb:
        eid = e["id"]
        if eid in excl or (incl is not None and eid not in incl):
            continue
        oof_path = sdir / "experiments" / eid / "oof.npy"
        if oof_path.is_file():
            oof_by_id[eid] = np.load(oof_path)

    if not oof_by_id:
        raise ValueError("No eligible experiments with OOF predictions found")

    # Compute common valid mask (handles TimeSeriesSplit where earliest rows have no OOF prediction)
    valid_mask = np.ones(len(y_full), dtype=bool)
    for arr in oof_by_id.values():
        m = ~np.isnan(arr).any(axis=1) if arr.ndim == 2 else ~np.isnan(arr)
        valid_mask &= m

    ens = fit_caruana_ensemble(
        oof_by_id,
        y_full,
        metric_name=metric,
        task=task,
        classes=classes,
        max_models=max_models,
        valid_mask=valid_mask,
    )
    pp = fit_postprocessing(
        ens["blended_oof"],
        y_full,
        metric_name=metric,
        task=task,
        classes=classes,
        mode=postprocess,
        valid_mask=valid_mask,
    )

    summary = {
        "weights": ens["weights"],
        "oof_score": ens["oof_score"],
        "best_single_id": ens["best_single_id"],
        "best_single_score": ens["best_single_score"],
        "postprocess": pp,
        "final_score": float(pp["score"]),
        "created_at": datetime.now(UTC).isoformat(),
    }
    (sdir / "ensemble.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.save(sdir / "ensemble_oof.npy", ens["blended_oof"])
    build_report(sdir)
    return summary


def predict_with_session(
    session_dir: str | Path,
    data_path: str | Path,
    *,
    output_path: str | Path | None = None,
    preset_override: str | None = None,
    estimator_factory: EstimatorFactory = default_estimator_factory,
) -> dict[str, Any]:
    """Refit winning ensemble (or best single experiment) on 100% of training data and score new rows."""
    sdir = Path(session_dir).expanduser().resolve()
    manifest = json.loads((sdir / "manifest.json").read_text())
    lb: list[dict[str, Any]] = json.loads((sdir / "leaderboard.json").read_text())
    lb_map = {e["id"]: e for e in lb}
    train_df = pd.read_parquet(sdir / "train_snapshot.parquet")
    test_df = load_dataframe(data_path)

    task: TaskType = manifest["task"]
    target = manifest["target"]
    classes: list[str] | None = manifest["classes"]
    feature_cols: list[str] = manifest["feature_columns"]

    missing_cols = [c for c in feature_cols if c not in test_df.columns]
    if missing_cols:
        raise ValueError(f"Test dataset is missing required columns: {missing_cols}")

    ens_path = sdir / "ensemble.json"
    if ens_path.is_file():
        ens_meta = json.loads(ens_path.read_text())
        weights: dict[str, float] = ens_meta["weights"]
        pp = ens_meta.get("postprocess", {"kind": "none"})
    else:
        higher = bool(manifest["higher_is_better"])
        best = sorted(lb, key=lambda e: float(e["cv_score"]), reverse=higher)[0]
        weights = {best["id"]: 1.0}
        pp = {"kind": "none"}

    X_train_full = train_df[feature_cols].copy()
    y_train_full = (
        train_df[target].astype(str).to_numpy()
        if task == "classification"
        else pd.to_numeric(train_df[target], errors="raise").to_numpy(dtype=np.float64)
    )
    X_test_full = test_df[feature_cols].copy()

    preds_by_id: dict[str, np.ndarray] = {}
    for eid in weights:
        meta = lb_map[eid]
        mod = _load_experiment_module(Path(meta["script_path"])) if meta.get("script_path") else None
        X_tr, X_te, y_tr_fit, inv_target = _apply_experiment_fold(
            mod, X_train_full, y_train_full, X_test_full
        )
        preset = preset_override or meta.get("preset") or "balanced"
        members = None if preset_override else meta.get("members")
        est = estimator_factory(task, preset, members, int(meta["seed"]))
        est.fit(X_tr, y_tr_fit)
        if task == "classification":
            assert classes is not None
            raw_probs = np.asarray(est.predict_proba(X_te), dtype=np.float64)
            preds_by_id[eid] = _align_proba(raw_probs, est.classes_, classes)
        else:
            raw_preds = np.asarray(est.predict(X_te), dtype=np.float64).reshape(-1)
            if inv_target is not None:
                raw_preds = np.asarray(inv_target(raw_preds), dtype=np.float64).reshape(-1)
            preds_by_id[eid] = raw_preds

    blended = blend_predictions(preds_by_id, weights, task=task)
    if task == "classification":
        assert classes is not None
        if pp.get("kind") == "temperature":
            blended = apply_temperature(blended, float(pp["temperature"]))
        if len(classes) == 2 and pp.get("kind") == "threshold":
            pred_idx = (blended[:, 1] >= float(pp["threshold"])).astype(np.int64)
        else:
            pred_idx = np.argmax(blended, axis=1)
        pred_labels = [classes[int(i)] for i in pred_idx]
        out_df = pd.DataFrame({"prediction": pred_labels})
        for j, c in enumerate(classes):
            out_df[f"prob_{c}"] = np.round(blended[:, j], 6)
    else:
        out_df = pd.DataFrame({"prediction": blended})

    # Copy any non-feature passthrough columns (e.g. row IDs) beside predictions
    extra_cols = [c for c in test_df.columns if c not in feature_cols and c != target]
    if extra_cols:
        out_df = pd.concat([test_df[extra_cols].reset_index(drop=True), out_df], axis=1)

    dest = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else Path(data_path).expanduser().resolve().with_name(f"{Path(data_path).stem}_predictions.csv")
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() in {".parquet", ".pq"}:
        out_df.to_parquet(dest, index=False)
    else:
        out_df.to_csv(dest, index=False)

    result: dict[str, Any] = {
        "output_path": str(dest),
        "n_rows": int(len(out_df)),
        "models_used": weights,
        "postprocess": pp,
    }
    if target in test_df.columns and not test_df[target].isna().any():
        y_holdout = (
            test_df[target].astype(str).to_numpy()
            if task == "classification"
            else pd.to_numeric(test_df[target], errors="raise").to_numpy(dtype=np.float64)
        )
        th = float(pp["threshold"]) if pp.get("kind") == "threshold" else None
        result["holdout_metric"] = manifest["metric"]
        result["holdout_score"] = score_predictions(
            manifest["metric"], y_holdout, blended, classes=classes, threshold=th
        )
    return result
