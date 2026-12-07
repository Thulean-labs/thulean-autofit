# Thulean Modeling Guidance (`thulean-tfm-57m`)

Read this before writing your first experiment. Every rule below reflects how
Thulean's production EU H100 inference engine (`kumo-v2` TabArena recipe) actually
processes tables.

---

## 1. Presets, Limits & Runtime

| Preset | Members | Best For | 10k × 20 Fit | 100k × 20 Fit |
| --- | ---: | --- | ---: | ---: |
| `fast` | **4** | Quick exploration with full transforms + categorical encodings + global SVD | `~1.0s` | `~9s` |
| `balanced` | **8** | Default CV iteration & production accuracy/speed balance | `~1.3s` | `~18.5s` |
| `best` | **16** | **Maximum TabArena accuracy** — use on winning pipelines & final ensemble | `~2.5s` | `~37s` |

- **Explicit member count:** You can pass `--members N` (up to `32`) when maximum ensembling is desired on small/medium tables.
- **Hard guardrails:** `200,000` support rows · `100,000` query rows/call · `2,000` features (`500` columns/member with balanced round-robin coverage) · `10,000,000` cells · `64 MiB` HTTP body.
- **EU Residency & Privacy:** Inference runs on EU H100s (`region="eu"`), control plane in Stockholm (`eu-north-1`), zero training on customer data, stateless `cache_context=False` during CV folds leaves zero disk trace.

---

## 2. What Thulean Already Handles Natively (DO NOT Do These Anti-Patterns!)

Thulean's server-side `kumo-v2` preprocessor already runs these across ensemble members — duplicating them in your pipeline wastes experiments and often **hurts** accuracy:

| Anti-Pattern | Why to Skip It |
| --- | --- |
| `StandardScaler` / `MinMaxScaler` / `RobustScaler` / `QuantileTransformer` | Redundant — Thulean already cycles `identity`, `power` (Yeo-Johnson), `robust`, and `rank_gaussian` across ensemble members. |
| Median/mean missing-value imputation | Destroys signal — Thulean preserves NaN missingness natively. |
| `is_missing_X` binary flags | Redundant — Thulean already encodes missingness indicators internally. |
| `OneHotEncoder` on string categoricals | Wastes column budget — Thulean natively applies `shuffle`, `numeric`, and `onehot` categorical encodings + frequency counts across members. |
| Global PCA / SVD on all numeric columns | Redundant — members `3, 6, 9, 12, 15` already append global SVD components natively. |
| Sweeping `seed` / re-running unchanged pipelines | Overfits fold noise — `thulean-autofit` already assigns a fresh deterministic seed per experiment. |
| Computing group stats or scalers across `X_val` | **Leakage** — every transformation must fit strictly on `(X_train, y_train)` inside `transform_fold` or `fit()`. |

---

## 3. High-Leverage Feature Ideas That Consistently Beat Plain Thulean

Prioritize experiments in roughly this order based on the dataset audit:

### A. Cast Integer-Coded Nominals to Strings (Huge Win!)
Thulean treats `int`/`float` columns as continuous numeric features and `str`/`object`/`category` columns as categoricals.
- Datasets like UCI Student Dropout, credit scoring, medical/insurance codes, or store/product IDs often store **unordered categories as integers** (`Course=9119`, `Occupation=39`, `Region=4`).
- Casting truly nominal integer columns to `str` (`X[col] = X[col].astype("string")`) unlocks Thulean's native `shuffle / numeric / onehot` categorical encoder + frequency counts!
- **Tip:** Keep ordinal/count integers (e.g., `age`, `num_children`, `grade_1st_sem`) as numeric; only cast unordered codes to string. Test both conservative and broader sets!

### B. Datetime & Temporal Expansion
Thulean expects numeric or string columns — raw timestamp strings look like high-cardinality opaque strings.
- Parse datetimes and extract numeric `epoch_seconds`, `year`, `month`, `day`, `dayofweek`, `hour`, cyclical `sin/cos` encodings, and **elapsed differences between pairs of dates** (e.g. `account_age_days`, `days_since_last_order`).
- Drop the raw timestamp string after extracting numeric components.

### C. Domain Ratios, Differences & Row Summaries
In-context transformers excel when nonlinear domain ratios are made explicit:
- Ratios: `debt / (income + 1e-6)`, `approved_units / (enrolled_units + 1e-6)`, `spend_30d / (spend_365d + 1e-6)`.
- Temporal deltas / trends: `sem2_grade - sem1_grade`, `current_balance - prev_balance`.
- Row-wise summaries over homogeneous numeric blocks (e.g. `sum`, `mean`, `std`, `max`, `count_zero`, `count_missing` across monthly/semester columns).
- Avoid blind O(d^2) all-pairs products on wide tables (>40 cols); pick targeted domain interactions.

### D. Leak-Free Group Aggregations & Lookup Table Joins
When rows share an entity or cohort key (e.g., `customer_id`, `course`, `region`, `merchant_id`):
- Compute group aggregations (`mean`, `std`, `min`, `max`, `count`, deviation `x - group_mean`, z-score) **strictly on `X_train`** and join onto both `X_train` and `X_val`.
- For auxiliary relational tables (e.g., `orders.csv`, `transactions.csv`), aggregate per foreign key before joining (filter strictly before the target timestamp for time-series tasks!).

### E. High-Cardinality Strings & Free Text
- For categoricals with >50 unique values, compute smoothed **out-of-fold Bayesian target encoding** strictly inside `X_train` (using an inner 5-fold split on `X_train` to encode `X_train`, and full `X_train` mapping for `X_val`).
- For free-text columns, fit `TfidfVectorizer(max_features=2000)` + `TruncatedSVD(n_components=16)` strictly on `X_train` and append the dense components + simple text stats (`char_len`, `word_count`).

### F. Regression Target Transforms (`transform_target`)
For heavily skewed, nonnegative, or heavy-tailed regression targets (prices, claims, durations, counts):
- Export `transform_target(y)` (e.g. `np.log1p(np.clip(y, 0, None))` or `np.arcsinh(y)`) and `inverse_transform_target(y_pred)` (`np.expm1` / `np.sinh`) in your experiment script.
- Always A/B against untransformed baseline on the exact locked CV metric (in original target units!).

### G. Diversity for the Final Ensemble
Caruana ensembling gains the most when combining **genuinely diverse** top pipelines:
1. Plain raw features (`preset="best"`)
2. Nominal-cast + domain ratios (`preset="best"`)
3. Group aggregations / target-encoded view (`preset="best"`)
4. Pruned / feature-selected view (`preset="best"`)
5. *(Regression)* Log/asinh target-transformed view (`preset="best"`)
