---
name: thulean-autofit
description: >-
  Run an autonomous, leak-free tabular ML experiment loop on top of the Thulean
  Tabular Foundation Model API (https://api.thulean.ai). Audits data, locks
  cross-validation folds, scores a Thulean baseline, iterates hypothesis-driven
  feature engineering experiments, builds an out-of-fold Caruana ensemble with
  post-processing, generates an HTML report, and predicts on new CSV/Parquet files.
  Use when the user asks to "run autofit", build/improve a tabular classification
  or regression model on a CSV/Parquet dataset, or beat a baseline with Thulean.
---

# Thulean Autofit

Thulean Autofit is a disciplined, hypothesis-driven tabular modeling loop built on
**Thulean (`thulean-tfm-57m`, EU hosted, GDPR ready)**. Instead of guessing or tuning
hyperparameters blindly, every experiment is scored on the **exact same locked
cross-validation folds**, logged with its code & hypothesis, and combined via
out-of-fold Caruana ensembling.

Read [references/thulean-guidance.md](./references/thulean-guidance.md) **before**
writing your first feature-engineering experiment — it lists what Thulean's `kumo-v2`
recipe already does natively (anti-patterns to skip) and the highest-leverage
transformations that consistently beat plain baselines.

---

## Step 0: Check Setup & Quota Budget (`doctor`)

Before starting a session, run:

```bash
uvx --from git+https://github.com/Thulean-labs/thulean-autofit.git thulean-autofit doctor --json
```
*(Or `thulean-autofit doctor --json` if installed locally.)*

- If `api_key_set` is `false`, ask the user to set `THULEAN_API_KEY` (get a key at
  `https://app.thulean.ai/keys` or `https://thulean.ai/signup`) and stop until set.
- Note the user's remaining `fit_rows_per_day` quota. Each `K`-fold experiment fits
  roughly `(K - 1) * n_rows` support rows. Plan the experiment budget accordingly
  (e.g., `preset="fast"` (4 members) or `preset="balanced"` (8 members) during
  exploration, then `preset="best"` (16 members) on the top 2–3 winning pipelines).

---

## Step 1: Frame the Task & Lock CV Splits (`init`)

Confirm with the user (only ask what isn't already obvious from the prompt/data):
1. **Training file path** (`.csv`, `.tsv`, `.parquet`) and **target column**.
2. **Task & primary metric** (`roc_auc`, `log_loss`, `pr_auc`, `accuracy`, `balanced_accuracy`, `f1`, `f1_macro`, `rmse`, `mae`, `r2`; defaults: `roc_auc` for binary, `log_loss` for multiclass, `rmse` for regression).
3. **Validation split structure** (critical for leakage prevention!):
   - Independent rows → `stratified` (classification) or `kfold` (regression).
   - Repeated entities (customers, patients, stores) → `--cv group --group-col <col>`.
   - Temporal forecasting → `--cv time --time-col <col>`.
4. **Columns to drop** (ID columns, post-outcome leakage columns).
5. **Experiment budget** (default: 6–10 experiments + final ensemble).

Initialize the session and run the plain Thulean baseline (`exp_000_baseline`):

```bash
thulean-autofit init <data.csv> \
  --target <target> \
  --metric <metric> \
  --cv <stratified|kfold|group|time> \
  --folds 5 \
  [--group-col <col>] [--time-col <col>] [--drop <id_col>] \
  --preset balanced --json
```

Inspect the returned `audit` and `baseline` score:
- Share any audit warnings (ID columns, constant columns, datetime columns, **integer-coded categoricals**) with the user.
- **Never edit `splits.json` or `train_snapshot.parquet`** after `init`. Every experiment must compare apples-to-apples on the locked folds.

---

## Step 2: Iterative Feature Engineering Loop (`run`)

Consult [references/thulean-guidance.md](./references/thulean-guidance.md) and plan
targeted, diverse experiments. For each experiment:

1. Write a clean standalone Python file (e.g. `exp_001_cast_cats.py`) defining **either**:
   - `transform_fold(X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]`, **or**
   - `build_pipeline()` returning an `sklearn`-compatible transformer (`fit`/`transform`).
   - *(Optional for skewed regression targets: also define `transform_target(y)` and `inverse_transform_target(y_pred)`.)*
2. **Strict anti-leakage rule:** Every statistic (means, medians, quantiles, group aggregations, target encodings, frequency maps, SVD/TF-IDF) MUST be fitted strictly on `(X_train, y_train)` inside `transform_fold` / `fit()` — NEVER computed across `X_val` or the full dataset.
3. Run the experiment on the locked folds:

```bash
thulean-autofit run \
  --session <session_dir> \
  --name exp_001_cast_nominal_ints \
  --script exp_001_cast_cats.py \
  --hypothesis "Cast integer-coded nominal columns to strings so Thulean uses native categorical encodings" \
  --preset balanced --json
```

4. **Test diverse hypotheses** rather than tweaking one thing endlessly:
   - **Nominal integer casting:** Cast low-cardinality unordered integer codes to `str`.
   - **Datetime decomposition:** Convert timestamps to numeric epoch, calendar parts, cyclical sin/cos, and elapsed intervals.
   - **Domain ratios & differences:** Meaningful interactions, rates, deltas, and per-row summary stats.
   - **Leak-free group aggregations:** Per-group mean/std/z-score/count/rank learned on `X_train` and mapped onto `X_val` (and auxiliary lookup tables if provided).
   - **High-cardinality text / category encodings:** Smoothed out-of-fold target encoding or TF-IDF + TruncatedSVD on free-text columns.
   - **Regression target transforms:** `log1p` / `asinh` for heavy-tailed nonnegative targets.
   - **Feature pruning:** Drop noisy/high-missing/redundant columns if feature width is hurting signal.
5. **Upgrade winning pipelines to `preset="best"` (16 members):**
   Once you have 2–3 strong, genuinely different feature sets, re-run your best candidates with `--preset best` (16 members) so the final ensemble combines full-strength TabArena models.

---

## Step 3: Build Final Out-of-Fold Ensemble (`ensemble`)

After your experiments finish, combine diverse models via out-of-fold Caruana ensemble selection + post-processing:

```bash
thulean-autofit ensemble \
  --session <session_dir> \
  --postprocess auto --json
```

Check `ensemble.json` and `report_facts.json`. Report the exact numbers neutrally:
- Baseline CV score (`exp_000_baseline`)
- Best single experiment CV score and delta vs baseline
- Final ensemble CV score (and post-processing delta, if applied) + model weights
- Link to `<session_dir>/autofit-report.html` (offer to open it in the browser).

---

## Step 4: Predict & Score on New / Holdout Data (`predict`)

When the user provides a test or holdout CSV/Parquet file:

```bash
thulean-autofit predict \
  --session <session_dir> \
  --data <test.csv> \
  --output <predictions.csv> \
  --preset best --json
```

- Refits each winning ensemble member's pipeline on **100% of the training data**, blends predictions with the learned simplex weights & post-processing, preserves passthrough columns (like `id`), and writes `predictions.csv` (or `.parquet`).
- If `<test.csv>` contains the target column, `predict` automatically computes and returns `holdout_score` without leaking it into training.

---

## Quick Command Reference

| Task | Command |
| --- | --- |
| Check API key & remaining quota | `thulean-autofit doctor --json` |
| Audit data, lock CV & run baseline | `thulean-autofit init data.csv --target y --json` |
| Run one leak-free experiment | `thulean-autofit run --session DIR --name exp_001 --script exp.py --hypothesis "..." --json` |
| View ranked leaderboard | `thulean-autofit leaderboard --session DIR --json` |
| Build OOF ensemble + post-process | `thulean-autofit ensemble --session DIR --json` |
| Refit & predict on new CSV/Parquet | `thulean-autofit predict --session DIR --data test.csv --output preds.csv --json` |
| Regenerate HTML report | `thulean-autofit report --session DIR --json` |
