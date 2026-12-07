"""Dataset auditing and locked cross-validation split generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

from .metrics import TaskType

CVStrategy = Literal["auto", "stratified", "kfold", "group", "time"]


def load_dataframe(path: str | Path) -> pd.DataFrame:
    """Load CSV, TSV, Parquet, or Feather/Arrow file into a pandas DataFrame."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Dataset file not found: {p}")
    suf = p.suffix.lower()
    if suf in {".parquet", ".pq"}:
        return pd.read_parquet(p)
    if suf in {".feather", ".arrow", ".ipc"}:
        return pd.read_feather(p)
    if suf == ".tsv":
        return pd.read_csv(p, sep="\t")
    return pd.read_csv(p)


def infer_task(y: pd.Series) -> TaskType:
    """Infer classification vs regression from a target series."""
    if pd.api.types.is_bool_dtype(y) or pd.api.types.is_object_dtype(y) or isinstance(
        y.dtype, pd.CategoricalDtype
    ) or pd.api.types.is_string_dtype(y):
        return "classification"
    n_unique = int(y.nunique(dropna=True))
    if pd.api.types.is_integer_dtype(y) and n_unique <= 20 and n_unique < max(3, int(len(y) * 0.05)):
        return "classification"
    return "regression"


def audit_dataset(
    df: pd.DataFrame,
    *,
    target: str,
    task: TaskType,
    drop_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Audit dataset shape, dtypes, missingness, integer-coded categoricals, and leakage warnings."""
    if target not in df.columns:
        raise ValueError(f"Target column {target!r} not found in columns: {list(df.columns)}")
    drop_set = set(drop_columns or [])
    feature_cols = [c for c in df.columns if c != target and c not in drop_set]
    n_rows = int(len(df))
    y = df[target]

    warnings: list[str] = []
    suspected_ids: list[str] = []
    int_coded_cats: list[str] = []
    datetime_cols: list[str] = []
    high_missing: list[str] = []
    constant_cols: list[str] = []

    if int(y.isna().sum()) > 0:
        warnings.append(f"Target {target!r} has {int(y.isna().sum())} missing values (dropped before CV).")

    for col in feature_cols:
        s = df[col]
        n_uniq = int(s.nunique(dropna=True))
        miss_frac = float(s.isna().mean())
        if n_uniq <= 1:
            constant_cols.append(col)
        if miss_frac >= 0.5:
            high_missing.append(col)
        low_name = col.lower()
        if n_rows >= 50 and n_uniq >= int(n_rows * 0.98) and (
            "id" in low_name or pd.api.types.is_integer_dtype(s) or pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s)
        ):
            if "id" in low_name or low_name in {"index", "row_id", "uuid"}:
                suspected_ids.append(col)
        if pd.api.types.is_integer_dtype(s) and 2 <= n_uniq <= 50:
            int_coded_cats.append(col)
        if pd.api.types.is_datetime64_any_dtype(s) or (
            (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s))
            and any(tok in low_name for tok in ("date", "time", "timestamp", "_at"))
        ):
            datetime_cols.append(col)

    if suspected_ids:
        warnings.append(f"Suspected ID columns (consider --drop): {suspected_ids}")
    if constant_cols:
        warnings.append(f"Constant/empty columns: {constant_cols}")
    if int_coded_cats:
        warnings.append(
            f"Integer-coded low-cardinality columns ({len(int_coded_cats)}): {int_coded_cats[:10]}. "
            "Thulean treats integers as numeric; casting truly nominal codes to str in an experiment can boost accuracy."
        )
    if datetime_cols:
        warnings.append(
            f"Datetime-like columns detected: {datetime_cols}. Convert to numeric features (epoch, calendar parts, elapsed deltas)."
        )

    target_info: dict[str, Any] = {"name": target, "task": task, "missing": int(y.isna().sum())}
    if task == "classification":
        vc = y.dropna().astype(str).value_counts()
        target_info["n_classes"] = int(len(vc))
        target_info["class_counts"] = {str(k): int(v) for k, v in vc.items()}
    else:
        yn = pd.to_numeric(y.dropna(), errors="coerce").dropna()
        target_info["min"] = float(yn.min()) if len(yn) else None
        target_info["median"] = float(yn.median()) if len(yn) else None
        target_info["max"] = float(yn.max()) if len(yn) else None
        target_info["mean"] = float(yn.mean()) if len(yn) else None
        target_info["std"] = float(yn.std()) if len(yn) else None
        target_info["zero_frac"] = float((yn == 0).mean()) if len(yn) else 0.0

    return {
        "n_rows": n_rows,
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
        "dropped_columns": sorted(drop_set),
        "target": target_info,
        "suspected_id_columns": suspected_ids,
        "integer_coded_categoricals": int_coded_cats,
        "datetime_columns": datetime_cols,
        "high_missing_columns": high_missing,
        "constant_columns": constant_cols,
        "warnings": warnings,
    }


def build_locked_splits(
    df: pd.DataFrame,
    *,
    target: str,
    task: TaskType,
    strategy: CVStrategy = "auto",
    n_folds: int = 5,
    group_col: str | None = None,
    time_col: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate deterministic, immutable CV fold indices locked for the entire session."""
    n = len(df)
    if n_folds < 2 or n_folds > n:
        raise ValueError(f"n_folds ({n_folds}) must be between 2 and dataset size ({n})")

    resolved = strategy
    if resolved == "auto":
        if time_col:
            resolved = "time"
        elif group_col:
            resolved = "group"
        elif task == "classification":
            resolved = "stratified"
        else:
            resolved = "kfold"

    y = df[target].to_numpy()
    idx = np.arange(n)
    folds: list[dict[str, list[int]]] = []

    if resolved == "time":
        if not time_col or time_col not in df.columns:
            raise ValueError("strategy='time' requires a valid --time-col present in the dataset")
        order = np.argsort(pd.to_datetime(df[time_col], errors="coerce").to_numpy(), kind="mergesort")
        splitter = TimeSeriesSplit(n_splits=n_folds)
        for tr, va in splitter.split(order):
            folds.append({"train": order[tr].tolist(), "val": order[va].tolist()})
    elif resolved == "group":
        if not group_col or group_col not in df.columns:
            raise ValueError("strategy='group' requires a valid --group-col present in the dataset")
        groups = df[group_col].to_numpy()
        if task == "classification":
            splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            for tr, va in splitter.split(idx, y.astype(str), groups):
                folds.append({"train": tr.tolist(), "val": va.tolist()})
        else:
            splitter = GroupKFold(n_splits=n_folds)
            for tr, va in splitter.split(idx, y, groups):
                folds.append({"train": tr.tolist(), "val": va.tolist()})
    elif resolved == "stratified":
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for tr, va in splitter.split(idx, y.astype(str)):
            folds.append({"train": tr.tolist(), "val": va.tolist()})
    else:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for tr, va in splitter.split(idx):
            folds.append({"train": tr.tolist(), "val": va.tolist()})

    return {
        "strategy": resolved,
        "n_folds": len(folds),
        "seed": seed,
        "group_col": group_col,
        "time_col": time_col,
        "n_rows": n,
        "folds": folds,
    }
