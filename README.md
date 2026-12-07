# Thulean Autofit

Autonomous, leak-free tabular ML agent skill, locked-CV experiment runner, out-of-fold Caruana ensembling, and single-file HTML reporting powered by [**Thulean**](https://thulean.ai) (`thulean-tfm-57m`, EU hosted, GDPR ready).

Works across **Claude Code**, **Antigravity**, **Cursor**, and the **CLI**.

---

## What It Does

1. **Audits your dataset** — flags ID columns, constant columns, missing targets, datetime columns, and integer-coded nominal columns.
2. **Locks immutable CV splits (`splits.json`)** — Stratified, Group, StratifiedGroup, TimeSeries, or K-Fold so every experiment compares apples-to-apples with zero leakage.
3. **Scores a Thulean baseline (`exp_000_baseline`)** via the official [`thulean`](https://pypi.org/project/thulean/) SDK (`fast=4`, `balanced=8`, `best=16` ensemble members).
4. **Iterates hypothesis-driven feature engineering** guided by Thulean-specific modeling rules (`references/thulean-guidance.md` — skips anti-patterns like scaling/imputing/one-hot encoding that Thulean's `kumo-v2` recipe already performs natively, and prioritizes high-leverage wins like casting nominal integers, domain ratios, datetime decomposition, and leak-free group aggregations).
5. **Ensembles & post-processes out-of-fold** — greedy Caruana simplex weighting + temperature scaling (`log_loss`) or threshold tuning (`f1`/`accuracy`).
6. **Generates a single-file report (`autofit-report.html`)** + machine-readable `report_facts.json` + one-command refit & prediction on new CSV/Parquet files.

---

## Installation

First set your Thulean API key (request access at [thulean.ai](https://thulean.ai) or grab your key at [app.thulean.ai/keys](https://app.thulean.ai/keys)):

```bash
export THULEAN_API_KEY="thu_live_..."
```

### Claude Code Plugin
```bash
claude plugin marketplace add Thulean-labs/thulean-autofit
claude plugin install thulean-autofit@thulean
```
*(Automatically registers the `thulean-autofit` skill and the local `thulean-mcp` CSV/Parquet MCP server.)*

### Antigravity / Cursor Skill
Copy `.agents/skills/thulean-autofit` into `~/.gemini/config/skills/thulean-autofit` (global) or your workspace's `.agents/skills/thulean-autofit`.

### Standalone CLI (`uv` / `pip`)
```bash
pip install git+https://github.com/Thulean-labs/thulean-autofit.git
# Or run directly without installing:
uvx --from git+https://github.com/Thulean-labs/thulean-autofit.git thulean-autofit doctor --json
```

---

## CLI Quickstart

```bash
# 1. Verify API key and remaining daily fit/predict quotas (free, CPU-only)
thulean-autofit doctor --json

# 2. Audit dataset, lock 5-fold CV splits, and run plain Thulean baseline
thulean-autofit init train.csv --target churn --metric roc_auc --folds 5 --preset balanced --json

# 3. Run a leak-free feature engineering experiment on the locked folds
thulean-autofit run \
  --session autofit_runs/<session_id> \
  --name exp_001_cast_nominals \
  --script exp_001.py \
  --hypothesis "Cast integer-coded nominal columns to strings for native categorical encoding" \
  --preset best --json

# 4. Build out-of-fold Caruana ensemble + post-processing & update autofit-report.html
thulean-autofit ensemble --session autofit_runs/<session_id> --postprocess auto --json

# 5. Refit winning ensemble on 100% of training data and score new rows
thulean-autofit predict \
  --session autofit_runs/<session_id> \
  --data test.csv \
  --output predictions.csv \
  --preset best --json
```

### Writing an Experiment Script (`exp_001.py`)

Define either `transform_fold(X_train, y_train, X_val)` or `build_pipeline()`:

```python
import numpy as np
import pandas as pd


def transform_fold(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Fit any statistics strictly on X_train!
    nominal_cols = ["course_code", "occupation_code"]
    for col in nominal_cols:
        if col in X_train.columns:
            X_train[col] = X_train[col].astype("string")
            X_val[col] = X_val[col].astype("string")
    return X_train, X_val
```

For heavily skewed regression targets, you may also export `transform_target(y)` and `inverse_transform_target(y_pred)`.

---

## Links

- **API & MCP Docs:** [https://api.thulean.ai/docs](https://api.thulean.ai/docs)
- **Python SDK:** [`thulean` on PyPI](https://pypi.org/project/thulean/)
- **Contact:** `tom@thulean.ai`
