"""End-to-end unit tests for thulean-autofit splits, metrics, session loop, ensemble, and report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from thulean_autofit.ensemble import apply_temperature, fit_caruana_ensemble, fit_postprocessing
from thulean_autofit.metrics import default_metric_for, score_predictions
from thulean_autofit.session import (
    build_session_ensemble,
    init_session,
    predict_with_session,
    run_experiment,
)
from thulean_autofit.splits import audit_dataset, build_locked_splits


def _mock_estimator_factory(task, preset, members, seed):
    if task == "classification":
        return LogisticRegression(max_iter=500, random_state=seed % 10000)
    return Ridge(alpha=1.0)


def _make_classification_csv(path: Path, n: int = 120, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    code = rng.integers(1, 6, size=n)
    logits = 1.8 * x1 - 1.1 * x2 + (code == 3).astype(float) * 1.4
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = np.where(probs > 0.5, "yes", "no")
    df = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "x1": x1,
            "x2": x2,
            "cat_code": code,
            "churn": y,
        }
    )
    df.to_csv(path, index=False)
    return path


def test_audit_and_locked_splits_all_strategies(tmp_path):
    csv_path = _make_classification_csv(tmp_path / "data.csv")
    df = pd.read_csv(csv_path)
    df["grp"] = np.arange(len(df)) // 4
    df["ts"] = pd.date_range("2025-01-01", periods=len(df), freq="D")

    audit = audit_dataset(df, target="churn", task="classification", drop_columns=["row_id"])
    assert "cat_code" in audit["integer_coded_categoricals"]
    assert audit["target"]["n_classes"] == 2
    assert default_metric_for("classification", 2) == "roc_auc"

    s_strat = build_locked_splits(df, target="churn", task="classification", strategy="stratified", n_folds=4)
    assert len(s_strat["folds"]) == 4

    s_grp = build_locked_splits(df, target="churn", task="classification", strategy="group", group_col="grp", n_folds=4)
    for fold in s_grp["folds"]:
        assert set(df.iloc[fold["train"]]["grp"]).isdisjoint(set(df.iloc[fold["val"]]["grp"]))

    s_time = build_locked_splits(df, target="churn", task="classification", strategy="time", time_col="ts", n_folds=3)
    for fold in s_time["folds"]:
        assert max(fold["train"]) < min(fold["val"])


def test_full_classification_session_ensemble_predict_and_report(tmp_path):
    train_csv = _make_classification_csv(tmp_path / "train.csv", n=120, seed=1)
    test_csv = _make_classification_csv(tmp_path / "test.csv", n=30, seed=2)

    init_res = init_session(
        train_csv,
        target="churn",
        sessions_root=tmp_path / "runs",
        metric="roc_auc",
        cv_strategy="stratified",
        n_folds=4,
        drop_columns=["row_id"],
        baseline_preset="balanced",
        estimator_factory=_mock_estimator_factory,
    )
    sdir = Path(init_res["session_dir"])
    assert (sdir / "splits.json").is_file()
    assert (sdir / "autofit-report.html").is_file()
    assert init_res["baseline"]["cv_score"] > 0.7

    # Experiment 1: add engineered interaction feature strictly inside transform_fold
    exp_script = tmp_path / "exp_001.py"
    exp_script.write_text(
        """import pandas as pd
def transform_fold(X_train, y_train, X_val):
    for df in (X_train, X_val):
        df["x1_minus_x2"] = df["x1"] - df["x2"]
        df["is_code_3"] = (df["cat_code"] == 3).astype(float)
    return X_train, X_val
"""
    )
    exp1 = run_experiment(
        sdir,
        name="exp_001_interactions",
        script_path=exp_script,
        hypothesis="Add domain difference and indicator for cat_code==3",
        preset="best",
        estimator_factory=_mock_estimator_factory,
    )
    assert exp1["cv_score"] >= init_res["baseline"]["cv_score"] - 0.05

    ens = build_session_ensemble(sdir, postprocess="auto")
    assert sum(ens["weights"].values()) > 0.999
    assert ens["final_score"] >= min(init_res["baseline"]["cv_score"], exp1["cv_score"])

    pred_out = tmp_path / "preds.csv"
    pred_res = predict_with_session(
        sdir,
        test_csv,
        output_path=pred_out,
        estimator_factory=_mock_estimator_factory,
    )
    assert pred_out.is_file()
    out_df = pd.read_csv(pred_out)
    assert len(out_df) == 30
    assert "row_id" in out_df.columns
    assert "prediction" in out_df.columns
    assert "prob_yes" in out_df.columns
    assert pred_res["holdout_score"] > 0.7

    facts = json.loads((sdir / "report_facts.json").read_text())
    assert len(facts["experiments"]) == 2
    html_text = (sdir / "autofit-report.html").read_text()
    assert "Thulean Autofit Report" in html_text
    assert "exp_001_interactions" in html_text


def test_regression_target_transform_and_postprocessing(tmp_path):
    rng = np.random.default_rng(9)
    n = 100
    x = rng.normal(size=(n, 3))
    y = np.exp(1.2 + 0.8 * x[:, 0] - 0.4 * x[:, 1] + rng.normal(0, 0.1, n))
    train_csv = tmp_path / "reg.csv"
    pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "price": y}).to_csv(train_csv, index=False)

    init_res = init_session(
        train_csv,
        target="price",
        sessions_root=tmp_path / "runs",
        metric="rmse",
        n_folds=4,
        estimator_factory=_mock_estimator_factory,
    )
    sdir = Path(init_res["session_dir"])

    exp_script = tmp_path / "exp_log.py"
    exp_script.write_text(
        """import numpy as np
def transform_target(y):
    return np.log1p(np.clip(y, 0.0, None))
def inverse_transform_target(y_pred):
    return np.expm1(y_pred)
def transform_fold(X_train, y_train, X_val):
    return X_train, X_val
"""
    )
    exp_log = run_experiment(
        sdir,
        name="exp_001_log_target",
        script_path=exp_script,
        hypothesis="Log1p target transform for exponential regression target",
        estimator_factory=_mock_estimator_factory,
    )
    assert exp_log["cv_score"] < init_res["baseline"]["cv_score"]

    # Direct post-processing unit checks (temperature & threshold)
    y_bin = np.array(["no", "no", "yes", "yes"] * 10)
    overconf = np.tile([[0.99, 0.01], [0.2, 0.8], [0.01, 0.99], [0.8, 0.2]], (10, 1))
    pp_t = fit_postprocessing(overconf, y_bin, metric_name="log_loss", task="classification", classes=["no", "yes"], mode="temperature")
    assert pp_t["kind"] == "temperature"
    assert pp_t["score"] < score_predictions("log_loss", y_bin, overconf, classes=["no", "yes"])
    assert np.allclose(apply_temperature(overconf, 1.5).sum(axis=1), 1.0)

    ens = fit_caruana_ensemble(
        {"a": overconf, "b": apply_temperature(overconf, 2.0)},
        y_bin,
        metric_name="log_loss",
        task="classification",
        classes=["no", "yes"],
    )
    assert sum(ens["weights"].values()) > 0.999
