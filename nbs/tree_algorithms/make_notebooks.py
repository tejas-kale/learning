"""Generate all 5 ML learning notebooks for the M5 Forecasting project.
Polars-native version: all data ops use polars; numpy extracted only for sklearn.
"""
import nbformat as nbf
from pathlib import Path

NBS = Path(__file__).parent

def code(src): return nbf.v4.new_code_cell(src.strip())
def md(src):   return nbf.v4.new_markdown_cell(src.strip())

def write_nb(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3", "language": "python", "name": "python3"
    }
    with open(NBS / name, "w") as f:
        nbf.write(nb, f)
    print(f"Wrote {NBS / name}")


# ─────────────────────────────────────────────────────────────────────────────
# Shared blocks
# ─────────────────────────────────────────────────────────────────────────────

SETUP = """\
import sys, warnings, os, gc
warnings.filterwarnings("ignore")
sys.path.insert(0, "/workspaces/learning/nbs/tree_algorithms")

import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

%matplotlib inline
plt.rcParams.update({"figure.dpi": 100, "figure.figsize": (9, 4),
                     "axes.spines.top": False, "axes.spines.right": False})
"""


def load_data_block(n_sk):
    """Memory-safe LOAD_DATA: precomputes RMSSE norm + naive then deletes DataFrames."""
    return f"""\
%%time
from utils.data import build_base_df, time_split, encode_categoricals
from utils.features import build_features, get_feature_cols
from utils.eval import (compute_rmsse, naive_forecast, make_comparison_table,
                         precompute_rmsse_norm, compute_rmsse_np)

# 1. Build feature DataFrame
df = build_base_df()
df = build_features(df)
lag_cols = [c for c in df.columns if c.startswith("lag_") or c.startswith("rmean_")]
df = df.drop_nulls(subset=lag_cols)
df = encode_categoricals(df)
train, val = time_split(df)
del df; gc.collect()
feature_cols = get_feature_cols(train)

# 2. Precompute RMSSE norm + naive baseline while DataFrames are alive
rmsse_norm  = precompute_rmsse_norm(train)
naive_val   = naive_forecast(train, val)
naive_rmsse = compute_rmsse(train, naive_val, pred_col="pred")
val_ids     = naive_val["id"].to_numpy()
val_demand  = naive_val["demand"].to_numpy()

# 3. Sub-sample for sklearn + extract numpy
rng = np.random.default_rng(0)
n_sk = min({n_sk}, len(train))
idx  = rng.choice(len(train), n_sk, replace=False)
X_tr  = train[idx].select(feature_cols).to_numpy().astype(np.float32)
y_tr  = train[idx]["demand"].to_numpy().astype(np.float32)
X_val = val.select(feature_cols).to_numpy().astype(np.float32)
y_val = val["demand"].to_numpy().astype(np.float32)

# 4. Free large DataFrames before sklearn loops
del train, val, naive_val; gc.collect()

print(f"Naive RMSSE : {{naive_rmsse:.4f}}")
print(f"X_tr        : {{X_tr.shape}}   X_val: {{X_val.shape}}")
print(f"Features    : {{len(feature_cols)}}")
"""



# NOTEBOOK 01 – Ridge & Lasso
# ─────────────────────────────────────────────────────────────────────────────
nb01 = [
    md("# 01 – Ridge & Lasso Regression for M5 Demand Forecasting\n\n"
       "**Learning objectives**\n"
       "- Understand why L2 (Ridge) and L1 (Lasso) regularisation matter when the feature matrix is wide.\n"
       "- See how a linear model handles count demand data and where it breaks.\n"
       "- Use SHAP `LinearExplainer` to interpret coefficients beyond raw magnitude."),
    code(SETUP),
    code(load_data_block(500_000)),
    md("## 1 Naïve baseline\n"
       "The naïve forecast repeats the last known 28-day window for each series — "
       "any model that can't beat it is useless. The naïve RMSSE is printed above."),
    md("## 2 Ridge regularisation sweep\n"
       "Ridge adds $\\lambda \\|\\mathbf{w}\\|_2^2$ to the loss. "
       "Too small → overfit; too large → underfit. Sweep `alpha` on a log scale."),
    code("""\
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from utils.eval import compute_rmsse

scaler   = StandardScaler()
Xs_tr    = scaler.fit_transform(X_tr)
Xs_val   = scaler.transform(X_val)

alphas = [0.01, 0.1, 1, 10, 100, 1_000, 10_000]
ridge_results = {}
for alpha in alphas:
    m = Ridge(alpha=alpha, solver="lsqr", max_iter=500)
    m.fit(Xs_tr, y_tr)
    preds = np.clip(m.predict(Xs_val), 0, None).astype(np.float32)
    ridge_results[alpha] = compute_rmsse_np(val_demand, preds, val_ids, rmsse_norm)
    print(f"  alpha={alpha:>8}: RMSSE={ridge_results[alpha]:.4f}")
"""),
    code("""\
fig, ax = plt.subplots()
ax.semilogx(list(ridge_results.keys()), list(ridge_results.values()),
            marker="o", color="steelblue")
ax.axhline(naive_rmsse, color="tomato", ls="--", label=f"Naïve {naive_rmsse:.3f}")
ax.set_xlabel("alpha (log scale)"); ax.set_ylabel("Val RMSSE")
ax.set_title("Ridge: regularisation strength vs. RMSSE")
ax.legend(); plt.tight_layout()
"""),
    md("## 3 Lasso regularisation sweep\n"
       "Lasso adds $\\lambda \\|\\mathbf{w}\\|_1$, which zeros out weak coefficients."),
    code("""\
from sklearn.linear_model import Lasso

lasso_results = {}
for alpha in alphas:
    m = Lasso(alpha=alpha, max_iter=200)
    m.fit(Xs_tr, y_tr)
    preds = np.clip(m.predict(Xs_val), 0, None).astype(np.float32)
    lasso_results[alpha] = compute_rmsse_np(val_demand, preds, val_ids, rmsse_norm)
    nz = (m.coef_ != 0).sum()
    print(f"  alpha={alpha:>8}: RMSSE={lasso_results[alpha]:.4f}  non-zero={nz}/{len(m.coef_)}")
"""),
    code("""\
fig, ax = plt.subplots()
ax.semilogx(list(ridge_results.keys()), list(ridge_results.values()),
            marker="o", label="Ridge", color="steelblue")
ax.semilogx(list(lasso_results.keys()), list(lasso_results.values()),
            marker="s", label="Lasso", color="darkorange")
ax.axhline(naive_rmsse, color="tomato", ls="--", label=f"Naïve {naive_rmsse:.3f}")
ax.set_xlabel("alpha (log scale)"); ax.set_ylabel("Val RMSSE")
ax.set_title("Ridge vs Lasso regularisation sweep"); ax.legend(); plt.tight_layout()
"""),
    md("## 4 Best Ridge model & residuals\n"
       "We inspect residuals to see *where* a linear model fails on count data."),
    code("""\
best_alpha = min(ridge_results, key=ridge_results.get)
print(f"Best Ridge alpha: {best_alpha}")
best_ridge = Ridge(alpha=best_alpha, solver="lsqr", max_iter=500)
best_ridge.fit(Xs_tr, y_tr)
ridge_preds = np.clip(best_ridge.predict(Xs_val), 0, None).astype(np.float32)
"""),
    code("""\
residuals = y_val - ridge_preds
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(ridge_preds[:5000], residuals[:5000], alpha=0.2, s=5, color="steelblue")
axes[0].axhline(0, color="tomato", lw=1)
axes[0].set_xlabel("Predicted demand"); axes[0].set_ylabel("Residual")
axes[0].set_title("Residuals vs. predictions")
axes[1].hist(residuals, bins=80, color="steelblue", edgecolor="none")
axes[1].axvline(0, color="tomato", lw=1)
axes[1].set_xlabel("Residual"); axes[1].set_ylabel("Count")
axes[1].set_title("Residual distribution"); plt.tight_layout()
"""),
    md("### Negative predictions\n"
       "A linear model can predict demand < 0 — meaningless for count data. "
       "Tree-based models naturally avoid this."),
    code("""\
raw_preds  = best_ridge.predict(Xs_val)
neg_frac   = (raw_preds < 0).mean()
print(f"Fraction of raw predictions < 0: {neg_frac:.2%}")

fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(raw_preds[raw_preds < 1], bins=60, color="tomato", edgecolor="none")
ax.axvline(0, color="black", lw=1.5)
ax.set_xlabel("Raw predicted demand"); ax.set_ylabel("Count")
ax.set_title(f"Negative predictions ({neg_frac:.1%} of val set)"); plt.tight_layout()
"""),
    md("## 5 SHAP – interpreting coefficients\n"
       "`LinearExplainer` gives exact Shapley values for linear models — more informative "
       "than raw coefficient magnitude when features are correlated."),
    code("""\
import shap
shap.initjs()

rng2       = np.random.default_rng(0)
shap_idx   = rng2.choice(len(Xs_val), 2000, replace=False)
Xs_shap    = Xs_val[shap_idx]

explainer   = shap.LinearExplainer(best_ridge, Xs_tr, feature_perturbation="interventional")
shap_values = explainer.shap_values(Xs_shap)
"""),
    code("""\
shap.summary_plot(shap_values, Xs_shap, feature_names=feature_cols,
                  max_display=15, show=False)
plt.title("SHAP summary – Ridge"); plt.tight_layout()
"""),
    code("""\
shap.waterfall_plot(
    shap.Explanation(values=shap_values[0], base_values=explainer.expected_value,
                     data=Xs_shap[0], feature_names=feature_cols),
    max_display=12, show=False)
plt.tight_layout()
"""),
    md("## 6 Comparison table"),
    code("""\
ridge_rmsse = compute_rmsse_np(val_demand, ridge_preds, val_ids, rmsse_norm)
make_comparison_table({"Naïve": naive_rmsse, "Ridge (best alpha)": ridge_rmsse})
"""),
    md("## 7 Scaling Up\n"
       "The pipeline uses the last 3 years of CA sales (~11 M rows, 500 k sub-sampled for training).\n"
       "For the full 50-state dataset:\n"
       "- `build_base_df(ca_only=False)` to load all states\n"
       "- `SGDRegressor` for truly massive data (partial-fit / mini-batch)"),
    md("## 8 Where This Model Falls Short\n\n"
       "| Limitation | Why it breaks here |\n"
       "|---|---|\n"
       "| **Non-negative demand** | Linear output can be negative; clipping introduces bias. |\n"
       "| **Multiplicative seasonality** | Weekly effects multiply demand; linear models add them. |\n"
       "| **No interactions** | SNAP promotion *and* weekend together is not captured without explicit crosses. |\n"
       "| **Zero-inflation** | Many items are zero most days; the model under-predicts zeros. |"),
]

# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 02 – Decision Trees
# ─────────────────────────────────────────────────────────────────────────────
nb02 = [
    md("# 02 – Decision Trees for M5 Demand Forecasting\n\n"
       "**Learning objectives**\n"
       "- Understand how a decision tree partitions feature space with axis-aligned rectangles.\n"
       "- Visualise the depth vs. RMSSE trade-off and the instability of a single tree.\n"
       "- Compare impurity importance vs. SHAP TreeExplainer values."),
    code(SETUP),
    code(load_data_block(500_000)),
    md("## 1 Naïve baseline\n"
       "Naïve RMSSE is printed above in the data loading cell."),
    md("## 2 Visualise a shallow tree\n"
       "A depth-3 tree is interpretable enough to draw."),
    code("""\
from sklearn.tree import DecisionTreeRegressor, plot_tree

tree_shallow = DecisionTreeRegressor(max_depth=3, random_state=42)
tree_shallow.fit(X_tr, y_tr)

fig, ax = plt.subplots(figsize=(18, 6))
plot_tree(tree_shallow, feature_names=feature_cols, max_depth=3,
          filled=True, impurity=False, ax=ax, fontsize=7)
ax.set_title("Decision Tree – depth 3"); plt.tight_layout()
"""),
    md("## 3 Depth vs. Val-RMSSE\n"
       "Shallow trees underfit; deep trees overfit. We find the sweet spot."),
    code("""\
from utils.eval import compute_rmsse

depths = [2, 4, 6, 8, 12, 16, 20, None]
depth_results = {}
for d in depths:
    m = DecisionTreeRegressor(max_depth=d, random_state=42)
    m.fit(X_tr, y_tr)
    preds = np.clip(m.predict(X_val), 0, None).astype(np.float32)
    depth_results[str(d)] = compute_rmsse_np(val_demand, preds, val_ids, rmsse_norm)
    print(f"  depth={str(d):>4}:  RMSSE={depth_results[str(d)]:.4f}")
"""),
    code("""\
labels = list(depth_results.keys()); vals = list(depth_results.values())
fig, ax = plt.subplots()
ax.plot(labels, vals, marker="o", color="steelblue")
ax.axhline(naive_rmsse, color="tomato", ls="--", label=f"Naïve {naive_rmsse:.3f}")
ax.set_xlabel("max_depth (None = unlimited)"); ax.set_ylabel("Val RMSSE")
ax.set_title("Decision tree depth vs. RMSSE"); ax.legend(); plt.tight_layout()
"""),
    md("## 4 Best tree"),
    code("""\
best_depth = int(sorted(depth_results, key=depth_results.get)[0])
print(f"Best depth: {best_depth}")
best_tree  = DecisionTreeRegressor(max_depth=best_depth, random_state=42)
best_tree.fit(X_tr, y_tr)
tree_preds = np.clip(best_tree.predict(X_val), 0, None).astype(np.float32)
"""),
    md("## 5 Instability: a single tree is high-variance\n"
       "A small change in training data → very different tree.  This motivates bagging."),
    code("""\
n_seeds = 6
rmsse_per_seed = []
rng = np.random.default_rng(0)
seeds = rng.integers(0, 9999, n_seeds)
for seed in seeds:
    sub = rng.choice(len(X_tr), int(0.8 * len(X_tr)), replace=False)
    m = DecisionTreeRegressor(max_depth=best_depth, random_state=int(seed))
    m.fit(X_tr[sub], y_tr[sub])
    preds = np.clip(m.predict(X_val), 0, None).astype(np.float32)
    rmsse_per_seed.append(compute_rmsse_np(val_demand, preds, val_ids, rmsse_norm))

print(f"RMSSE across {n_seeds} seeds: "
      f"mean={np.mean(rmsse_per_seed):.4f}  std={np.std(rmsse_per_seed):.4f}")
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(range(n_seeds), rmsse_per_seed, color="steelblue", edgecolor="white")
ax.axhline(np.mean(rmsse_per_seed), color="tomato", ls="--", label="mean")
ax.set_xlabel("Bootstrap sample"); ax.set_ylabel("RMSSE"); ax.legend()
ax.set_title("Single-tree RMSSE variance across seeds"); plt.tight_layout()
"""),
    md("## 6 Feature importance: impurity vs. SHAP\n"
       "Impurity-based importance (MDI) is biased towards high-cardinality features."),
    code("""\
import shap

rng2     = np.random.default_rng(1)
shap_idx = rng2.choice(len(X_val), 2000, replace=False)
X_shap   = X_val[shap_idx]

explainer   = shap.TreeExplainer(best_tree)
shap_values = explainer.shap_values(X_shap)

mean_shap = np.abs(shap_values).mean(axis=0)
mdi_imp   = best_tree.feature_importances_

order_shap = np.argsort(mean_shap)[::-1][:15]
order_mdi  = np.argsort(mdi_imp)[::-1][:15]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].barh([feature_cols[i] for i in order_mdi[::-1]], mdi_imp[order_mdi[::-1]], color="steelblue")
axes[0].set_title("Impurity importance (MDI)")
axes[1].barh([feature_cols[i] for i in order_shap[::-1]], mean_shap[order_shap[::-1]], color="darkorange")
axes[1].set_title("Mean |SHAP value|")
for ax in axes: ax.set_xlabel("Importance")
plt.suptitle("MDI vs SHAP"); plt.tight_layout()
"""),
    code("""\
shap.summary_plot(shap_values, X_shap, feature_names=feature_cols,
                  max_display=15, show=False)
plt.title("SHAP summary – Decision Tree"); plt.tight_layout()
"""),
    md("## 7 Comparison table"),
    code("""\
tree_rmsse = compute_rmsse_np(val_demand, tree_preds, val_ids, rmsse_norm)
make_comparison_table({"Naïve": naive_rmsse, "Decision Tree": tree_rmsse})
"""),
    md("## 8 Scaling Up\n"
       "- `min_samples_leaf` is an alternative to `max_depth` for leaf regularisation.\n"
       "- `ccp_alpha` (cost-complexity pruning) prunes the fitted tree."),
    md("## 9 Where This Model Falls Short\n\n"
       "| Limitation | Why it breaks here |\n"
       "|---|---|\n"
       "| **High variance** | Seeds above yield very different RMSSE. |\n"
       "| **Axis-aligned splits** | Cannot model smooth trends — every split produces a step function. |\n"
       "| **No sequential bias correction** | Each tree independently approximates targets; doesn't learn from errors. |\n\n"
       "**Next**: Random Forests aggregate many trees via bagging to dramatically reduce variance."),
]

# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 03 – Random Forests
# ─────────────────────────────────────────────────────────────────────────────
nb03 = [
    md("# 03 – Random Forests for M5 Demand Forecasting\n\n"
       "**Learning objectives**\n"
       "- Bagging as variance reduction.\n"
       "- OOB score as free cross-validation.\n"
       "- n_estimators convergence, max_features sweep.\n"
       "- MDI vs permutation importance vs SHAP — compare all three."),
    code(SETUP),
    code(load_data_block(300_000)),
    md("## 1 Naïve baseline\n"
       "Naïve RMSSE is printed above in the data loading cell."),
    md("## 2 How bagging reduces variance\n"
       "Each tree trains on a bootstrap sample and a random feature subset. "
       "Averaging $B$ trees reduces variance by $\\approx 1/B$ (for uncorrelated trees) "
       "while keeping bias similar to one tree."),
    md("## 3 n_estimators convergence\n"
       "More trees → lower variance with diminishing returns. "
       "OOB score evaluates each sample on trees that did not see it — free cross-validation."),
    code("""\
from sklearn.ensemble import RandomForestRegressor
from utils.eval import compute_rmsse

est_list = [5, 10, 20, 40, 80, 120, 200]
oob_scores = []; val_rmsse_rf = []
for n in est_list:
    rf = RandomForestRegressor(n_estimators=n, max_depth=12, max_features=0.5,
                               max_samples=0.4, n_jobs=-1, oob_score=True, random_state=42)
    rf.fit(X_tr, y_tr)
    oob_scores.append(rf.oob_score_)
    preds = np.clip(rf.predict(X_val), 0, None).astype(np.float32)
    val_rmsse_rf.append(compute_rmsse_np(val_demand, preds, val_ids, rmsse_norm))
    print(f"  n={n:>4}: OOB R²={oob_scores[-1]:.4f}  Val RMSSE={val_rmsse_rf[-1]:.4f}")
"""),
    code("""\
fig, ax1 = plt.subplots()
ax2 = ax1.twinx()
ax1.plot(est_list, val_rmsse_rf, marker="o", color="steelblue", label="Val RMSSE (left)")
ax1.axhline(naive_rmsse, color="tomato", ls="--", label=f"Naïve {naive_rmsse:.3f}")
ax2.plot(est_list, oob_scores, marker="s", color="green", ls="--", label="OOB R² (right)")
ax1.set_xlabel("n_estimators"); ax1.set_ylabel("Val RMSSE", color="steelblue")
ax2.set_ylabel("OOB R²", color="green")
ax1.set_title("Random Forest: n_estimators convergence")
lines1, l1 = ax1.get_legend_handles_labels(); lines2, l2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, l1 + l2, loc="upper right"); plt.tight_layout()
"""),
    md("## 4 max_features sweep\n"
       "`max_features` controls de-correlation between trees. "
       "Lower values → less correlated trees → more variance reduction."),
    code("""\
mf_vals = [0.2, 0.4, 0.6, 0.8, 1.0]; mf_results = {}
for mf in mf_vals:
    rf = RandomForestRegressor(n_estimators=50, max_depth=12, max_features=mf,
                               max_samples=0.4, n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_tr)
    preds = np.clip(rf.predict(X_val), 0, None).astype(np.float32)
    mf_results[mf] = compute_rmsse_np(val_demand, preds, val_ids, rmsse_norm)
    print(f"  max_features={mf:.1f}: RMSSE={mf_results[mf]:.4f}")
"""),
    code("""\
fig, ax = plt.subplots()
ax.plot(list(mf_results.keys()), list(mf_results.values()), marker="o", color="steelblue")
ax.axhline(naive_rmsse, color="tomato", ls="--", label=f"Naïve {naive_rmsse:.3f}")
ax.set_xlabel("max_features"); ax.set_ylabel("Val RMSSE")
ax.set_title("RF: max_features sweep"); ax.legend(); plt.tight_layout()
"""),
    md("## 5 Three feature importance methods\n"
       "- **MDI**: fast but biased towards high-cardinality features.\n"
       "- **Permutation**: model-agnostic, on held-out data — unbiased.\n"
       "- **SHAP TreeExplainer**: exact, consistent, reveals direction of effect."),
    code("""\
import shap
from sklearn.inspection import permutation_importance

rf_best = RandomForestRegressor(n_estimators=100, max_depth=12, max_features=0.5,
                                max_samples=0.4, n_jobs=-1, oob_score=True, random_state=42)
rf_best.fit(X_tr, y_tr)
preds_rf = np.clip(rf_best.predict(X_val), 0, None).astype(np.float32)

rng3     = np.random.default_rng(7)
shap_idx = rng3.choice(len(X_val), 2000, replace=False)
X_shap   = X_val[shap_idx]

mdi_imp  = rf_best.feature_importances_

perm_idx = rng3.choice(len(X_val), 8000, replace=False)
perm_res = permutation_importance(rf_best, X_val[perm_idx], y_val[perm_idx],
                                   n_repeats=5, n_jobs=-1, random_state=42)
perm_imp = perm_res.importances_mean

explainer   = shap.TreeExplainer(rf_best)
shap_values = explainer.shap_values(X_shap)
shap_imp    = np.abs(shap_values).mean(axis=0)
"""),
    code("""\
def norm(a): return a / (a.max() + 1e-12)
top_n  = 15
order  = np.argsort(shap_imp)[::-1][:top_n]
names  = [feature_cols[i] for i in order]
y_pos  = np.arange(top_n)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(y_pos - 0.25, norm(mdi_imp)[order],  height=0.25, label="MDI",         color="steelblue")
ax.barh(y_pos,        norm(perm_imp)[order], height=0.25, label="Permutation", color="darkorange")
ax.barh(y_pos + 0.25, norm(shap_imp)[order], height=0.25, label="SHAP",        color="green")
ax.set_yticks(y_pos); ax.set_yticklabels(names)
ax.set_xlabel("Normalised importance"); ax.set_title("MDI vs Permutation vs SHAP")
ax.legend(); plt.tight_layout()
"""),
    code("""\
shap.summary_plot(shap_values, X_shap, feature_names=feature_cols,
                  max_display=15, show=False)
plt.title("SHAP summary – Random Forest"); plt.tight_layout()
"""),
    md("## 6 Comparison table"),
    code("""\
rf_rmsse = compute_rmsse_np(val_demand, preds_rf, val_ids, rmsse_norm)
make_comparison_table({"Naïve": naive_rmsse, "Random Forest": rf_rmsse})
"""),
    md("## 7 Scaling Up\n"
       "- Increase `n_estimators` to 300-500 (returns plateau after ~150).\n"
       "- `n_jobs=-1` — each tree is independent, almost linear scaling with CPU count."),
    md("## 8 Where This Model Falls Short\n\n"
       "| Limitation | Why it breaks here |\n"
       "|---|---|\n"
       "| **Slow to train** | 100 trees × large bootstrap — parallelism helps but memory grows. |\n"
       "| **No sequential correction** | Trees don't learn from prior mistakes (unlike boosting). |\n"
       "| **Flat extrapolation** | Predicts constant values outside training range. |\n\n"
       "**Next**: Gradient Boosting builds trees sequentially on residuals — stronger bias correction."),
]

# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 04 – Gradient Boosting (sklearn)
# ─────────────────────────────────────────────────────────────────────────────
nb04 = [
    md("# 04 – Gradient Boosted Trees (sklearn) for M5 Demand Forecasting\n\n"
       "**Learning objectives**\n"
       "- Sequential boosting: fit each tree to the residuals of the previous ensemble.\n"
       "- `staged_predict` draws a validation learning curve without re-training.\n"
       "- Learning rate × n_estimators trade-off; stochastic subsampling regularisation."),
    code(SETUP),
    code(load_data_block(200_000)),
    md("## 1 Naïve baseline\n"
       "Naïve RMSSE is printed above in the data loading cell."),
    md("## 2 How gradient boosting works\n"
       "At step $m$, fit tree $h_m$ to pseudo-residuals "
       "$r_i = y_i - F_{m-1}(x_i)$ (for squared loss). "
       "The ensemble is $F_M(x) = F_0(x) + \\nu \\sum_{m=1}^M h_m(x)$ "
       "where $\\nu$ is the learning rate."),
    md("## 3 Staged predict – learning curve\n"
       "`staged_predict` yields predictions after each additional tree — "
       "we train once and get the full convergence curve."),
    code("""\
from sklearn.ensemble import GradientBoostingRegressor
from utils.eval import compute_rmsse

print(f"Training on {len(X_tr):,} rows...")
gbm = GradientBoostingRegressor(
    n_estimators=200, learning_rate=0.1, max_depth=5,
    subsample=0.8, random_state=42)
gbm.fit(X_tr, y_tr)
print("Training complete.")
"""),
    code("""\
staged_rmsse = []
for preds_s in gbm.staged_predict(X_val):
    preds_c = np.clip(preds_s, 0, None).astype(np.float32)
    staged_rmsse.append(compute_rmsse_np(val_demand, preds_c, val_ids, rmsse_norm))

best_n = int(np.argmin(staged_rmsse)) + 1
print(f"Best n_estimators: {best_n}  RMSSE: {min(staged_rmsse):.4f}")

fig, ax = plt.subplots()
ax.plot(range(1, len(staged_rmsse) + 1), staged_rmsse, color="steelblue", lw=1.2)
ax.axvline(best_n, color="tomato", ls="--", label=f"Best n={best_n}")
ax.axhline(naive_rmsse, color="gray", ls=":", label=f"Naïve {naive_rmsse:.3f}")
ax.set_xlabel("n_estimators"); ax.set_ylabel("Val RMSSE")
ax.set_title("GBM staged learning curve"); ax.legend(); plt.tight_layout()
"""),
    md("## 4 Learning rate × n_estimators trade-off\n"
       "Smaller learning rate → finer updates → need more trees → often better minimum."),
    code("""\
lr_n_results = {}
for lr in [0.3, 0.1, 0.05]:
    gbm_lr = GradientBoostingRegressor(n_estimators=300, learning_rate=lr,
                                        max_depth=5, subsample=0.8, random_state=42)
    gbm_lr.fit(X_tr, y_tr)
    curve = []
    for preds_s in gbm_lr.staged_predict(X_val):
        preds_c = np.clip(preds_s, 0, None).astype(np.float32)
        curve.append(compute_rmsse_np(val_demand, preds_c, val_ids, rmsse_norm))
    lr_n_results[lr] = curve
    print(f"  lr={lr}: best RMSSE={min(curve):.4f} at n={np.argmin(curve)+1}")
"""),
    code("""\
fig, ax = plt.subplots()
colors = ["steelblue", "darkorange", "green"]
for (lr, curve), col in zip(lr_n_results.items(), colors):
    ax.plot(range(1, len(curve) + 1), curve, color=col, label=f"lr={lr}")
ax.axhline(naive_rmsse, color="gray", ls=":", label=f"Naïve {naive_rmsse:.3f}")
ax.set_xlabel("n_estimators"); ax.set_ylabel("Val RMSSE")
ax.set_title("GBM: lr × n_estimators"); ax.legend(); plt.tight_layout()
"""),
    md("## 5 Subsampling (Stochastic Gradient Boosting)\n"
       "`subsample < 1.0` introduces randomness per step — acts like a regulariser."),
    code("""\
sub_vals = [0.3, 0.5, 0.8, 1.0]; sub_results = {}
for s in sub_vals:
    gbm_s = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1,
                                       max_depth=5, subsample=s, random_state=42)
    gbm_s.fit(X_tr, y_tr)
    preds = np.clip(gbm_s.predict(X_val), 0, None).astype(np.float32)
    sub_results[s] = compute_rmsse_np(val_demand, preds, val_ids, rmsse_norm)
    print(f"  subsample={s}: RMSSE={sub_results[s]:.4f}")
"""),
    code("""\
fig, ax = plt.subplots()
ax.plot(list(sub_results.keys()), list(sub_results.values()), marker="o", color="steelblue")
ax.axhline(naive_rmsse, color="tomato", ls="--", label=f"Naïve {naive_rmsse:.3f}")
ax.set_xlabel("subsample fraction"); ax.set_ylabel("Val RMSSE")
ax.set_title("GBM: subsampling effect"); ax.legend(); plt.tight_layout()
"""),
    md("## 6 Depth comparison: GBM vs RF\n"
       "GBM needs shallower trees (depth 4-8) than RF — each tree handles a smaller residual problem."),
    code("""\
gbm_depth_res = {}
for d in [3, 5, 8, 12]:
    m = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1,
                                   max_depth=d, subsample=0.8, random_state=42)
    m.fit(X_tr, y_tr)
    preds = np.clip(m.predict(X_val), 0, None).astype(np.float32)
    gbm_depth_res[d] = compute_rmsse_np(val_demand, preds, val_ids, rmsse_norm)
    print(f"  depth={d}: RMSSE={gbm_depth_res[d]:.4f}")

fig, ax = plt.subplots()
ax.bar([str(d) for d in gbm_depth_res], list(gbm_depth_res.values()), color="steelblue")
ax.axhline(naive_rmsse, color="tomato", ls="--", label=f"Naïve {naive_rmsse:.3f}")
ax.set_xlabel("max_depth"); ax.set_ylabel("Val RMSSE")
ax.set_title("GBM: depth sweep"); ax.legend(); plt.tight_layout()
"""),
    md("## 7 SHAP"),
    code("""\
import shap

best_gbm = GradientBoostingRegressor(n_estimators=best_n, learning_rate=0.1,
                                      max_depth=5, subsample=0.8, random_state=42)
best_gbm.fit(X_tr, y_tr)

rng4     = np.random.default_rng(2)
shap_idx = rng4.choice(len(X_val), 2000, replace=False)
X_shap   = X_val[shap_idx]

explainer   = shap.TreeExplainer(best_gbm)
shap_values = explainer.shap_values(X_shap)
shap.summary_plot(shap_values, X_shap, feature_names=feature_cols,
                  max_display=15, show=False)
plt.title("SHAP summary – Gradient Boosting"); plt.tight_layout()
"""),
    md("## 8 Comparison table"),
    code("""\
from utils.eval import make_comparison_table
gbm_preds = np.clip(gbm.predict(X_val), 0, None).astype(np.float32)
gbm_rmsse = compute_rmsse_np(val_demand, gbm_preds, val_ids, rmsse_norm)
make_comparison_table({"Naïve": naive_rmsse, "GBM (sklearn)": gbm_rmsse})
"""),
    md("## 9 Scaling Up\n"
       "- sklearn GBM is pure-Python and single-threaded — fine for research.\n"
       "- `HistGradientBoostingRegressor` (histogram binning, multi-core) as a fast sklearn alternative.\n"
       "- **Notebook 05** shows LightGBM at full scale."),
    md("## 10 Where This Model Falls Short\n\n"
       "| Limitation | Why it breaks here |\n"
       "|---|---|\n"
       "| **Sequential = no parallelism** | Each tree depends on all previous; can't train simultaneously. |\n"
       "| **Pure Python, slow on large data** | 11 M rows would take hours. |\n"
       "| **No Poisson/count objective** | `squared_error` doesn't handle zero-inflated counts well. |\n\n"
       "**Next**: LightGBM — histogram binning, native categoricals, Poisson objective, 10–100× faster."),
]

# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 05 – LightGBM
# ─────────────────────────────────────────────────────────────────────────────
LGBM_SETUP = """\
import sys, warnings, os, gc
warnings.filterwarnings("ignore")
sys.path.insert(0, "/workspaces/learning/nbs/tree_algorithms")

import polars as pl
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns

%matplotlib inline
plt.rcParams.update({"figure.dpi": 100, "figure.figsize": (9, 4),
                     "axes.spines.top": False, "axes.spines.right": False})
"""

LGBM_LOAD = """\
%%time
from utils.data import build_base_df, time_split, encode_categoricals, CAT_COLS
from utils.features import build_features, get_feature_cols
from utils.eval import (compute_rmsse, naive_forecast, make_comparison_table,
                         precompute_rmsse_norm, compute_rmsse_np)

df = build_base_df()
df = build_features(df)
lag_cols = [c for c in df.columns if c.startswith("lag_") or c.startswith("rmean_")]
df = df.drop_nulls(subset=lag_cols)
df = encode_categoricals(df)
train, val = time_split(df)
del df; gc.collect()
feature_cols = get_feature_cols(train)

# Precompute RMSSE normalisation + naive baseline before freeing DataFrames
rmsse_norm  = precompute_rmsse_norm(train)
naive_val   = naive_forecast(train, val)
naive_rmsse = compute_rmsse(train, naive_val, pred_col="pred")
val_ids     = naive_val["id"].to_numpy()
val_demand  = naive_val["demand"].to_numpy()

# Sub-sample 1 M training rows for LightGBM (histogram binning is fast even at scale)
rng_lgb = np.random.default_rng(0)
n_lgb   = min(1_000_000, len(train))
idx_lgb = rng_lgb.choice(len(train), n_lgb, replace=False)

X_tr_lgb  = train[idx_lgb].select(feature_cols).to_numpy().astype(np.float32)
y_tr_lgb  = train[idx_lgb]["demand"].to_numpy().astype(np.float32)
X_val_lgb = val.select(feature_cols).to_numpy().astype(np.float32)
y_val_lgb = val["demand"].to_numpy().astype(np.float32)

cat_indices = [feature_cols.index(c) for c in CAT_COLS if c in feature_cols]
dtrain = lgb.Dataset(X_tr_lgb, label=y_tr_lgb, feature_name=feature_cols,
                     categorical_feature=cat_indices, free_raw_data=False)
dval   = lgb.Dataset(X_val_lgb, label=y_val_lgb, feature_name=feature_cols,
                     categorical_feature=cat_indices, free_raw_data=False, reference=dtrain)

del train, val, naive_val; gc.collect()
print(f"Naive RMSSE: {naive_rmsse:.4f}")
print(f"LightGBM training matrix: {X_tr_lgb.shape}   {X_tr_lgb.nbytes//1_000_000} MB  Features: {len(feature_cols)}")
"""

nb05 = [
    md("# 05 – LightGBM for M5 Demand Forecasting\n\n"
       "**Learning objectives**\n"
       "- LightGBM's histogram binning, leaf-wise growth, and GOSS.\n"
       "- Poisson and Tweedie objectives for non-negative count demand.\n"
       "- Demonstrate training-data leakage via shift=1 vs shift=28 lag features.\n"
       "- Tune key hyperparameters and sketch the recursive 28-step forecast loop."),
    code(LGBM_SETUP),
    code(LGBM_LOAD),
    md("## 1 Naïve baseline\n"
       "Naïve RMSSE is printed above. The naïve forecast repeats "
       "the last known 28-day window for each series."),
    md("## 2 LightGBM baseline – squared loss\n"
       "LightGBM builds trees leaf-wise (best-first) using histogram-binned "
       "feature values. This allows training on millions of rows in seconds."),
    code("""\
params_base = {
    "objective":        "regression_l2",
    "metric":           "rmse",
    "learning_rate":    0.05,
    "num_leaves":       255,
    "min_child_samples": 50,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq":     1,
    "verbosity":        -1,
    "seed":             42,
}
callbacks  = [lgb.log_evaluation(period=100)]
model_base = lgb.train(params_base, dtrain, num_boost_round=500,
                        valid_sets=[dval], callbacks=callbacks)
"""),
    code("""\
preds_base    = np.clip(model_base.predict(X_val_lgb), 0, None).astype(np.float32)
lgbm_base_rmsse = compute_rmsse_np(val_demand, preds_base, val_ids, rmsse_norm)
print(f"LightGBM (L2) Val RMSSE: {lgbm_base_rmsse:.4f}  (Naïve: {naive_rmsse:.4f})")
"""),
    md("## 3 Poisson vs Tweedie objectives\n"
       "Demand counts are **non-negative integers with many zeros**. "
       "Poisson ($E[y|x] = e^{F(x)}$) and Tweedie ($p$ interpolates Poisson–Gamma) "
       "are more principled losses than squared error."),
    code("""\
objectives = {
    "L2 (regression_l2)": "regression_l2",
    "Poisson":             "poisson",
    "Tweedie p=1.5":       "tweedie",
}
obj_results = {}
for label, obj in objectives.items():
    p = dict(params_base, objective=obj)
    if obj == "tweedie":
        p["tweedie_variance_power"] = 1.5
    m = lgb.train(p, dtrain, num_boost_round=300,
                  callbacks=[lgb.log_evaluation(period=999)])
    preds = np.clip(m.predict(X_val_lgb), 0, None).astype(np.float32)
    obj_results[label] = compute_rmsse_np(val_demand, preds, val_ids, rmsse_norm)
    print(f"  {label:28s}: RMSSE={obj_results[label]:.4f}")
"""),
    code("""\
fig, ax = plt.subplots(figsize=(8, 3))
ax.barh(list(obj_results.keys()), list(obj_results.values()), color="steelblue")
ax.axvline(naive_rmsse, color="tomato", ls="--", label=f"Naïve {naive_rmsse:.3f}")
ax.set_xlabel("Val RMSSE"); ax.set_title("LightGBM: objective comparison")
ax.legend(); plt.tight_layout()
"""),
    md("## 4 Leakage demo: shift=1 vs shift=28\n"
       "The minimum valid lag is **28 days** (the forecast horizon). "
       "A shift=1 lag leaks tomorrow's demand as a feature — "
       "the model appears miraculously accurate but fails in production."),
    code("""\
# Rebuild data with an explicitly leaky lag (shift=1)
df_leak = build_base_df()
df_leak = build_features(df_leak)
# Add leaky lag bypassing the safety check
df_leak = df_leak.with_columns(
    pl.col("demand").shift(1).over("id").alias("lag_t1")
)
lag_cols_l = [c for c in df_leak.columns if c.startswith("lag_") or c.startswith("rmean_")]
df_leak = df_leak.drop_nulls(subset=lag_cols_l)
df_leak = encode_categoricals(df_leak)
train_l, val_l = time_split(df_leak)
feat_cols_leak = get_feature_cols(df_leak)

idx_l  = rng_lgb.choice(len(train_l), min(1_000_000, len(train_l)), replace=False)
X_tr_l = train_l[idx_l].select(feat_cols_leak).to_numpy().astype(np.float32)
y_tr_l = train_l[idx_l]["demand"].to_numpy().astype(np.float32)
X_vl_l = val_l.select(feat_cols_leak).to_numpy().astype(np.float32)

cat_idx_l = [feat_cols_leak.index(c) for c in CAT_COLS if c in feat_cols_leak]
dtrain_l  = lgb.Dataset(X_tr_l, label=y_tr_l, feature_name=feat_cols_leak,
                         categorical_feature=cat_idx_l, free_raw_data=False)
dval_l    = lgb.Dataset(X_vl_l, label=val_l["demand"].to_numpy(),
                         feature_name=feat_cols_leak, categorical_feature=cat_idx_l,
                         free_raw_data=False, reference=dtrain_l)
del df_leak, train_l, val_l; gc.collect()
print(f"Leaky feature set: {feat_cols_leak}")
"""),
    code("""\
model_leak = lgb.train(params_base, dtrain_l, num_boost_round=300,
                        callbacks=[lgb.log_evaluation(period=999)])
# val_demand & val_ids are reusable (same IDs/demands as val_l: only features differ)
preds_leak = np.clip(model_leak.predict(X_vl_l), 0, None).astype(np.float32)
leak_rmsse = compute_rmsse_np(val_demand, preds_leak, val_ids, rmsse_norm)

print(f"Leaky model Val RMSSE:   {leak_rmsse:.4f}  ← looks amazing!")
print(f"Correct model Val RMSSE: {lgbm_base_rmsse:.4f}")
print(f"Naïve Val RMSSE:         {naive_rmsse:.4f}")
"""),
    code("""\
labels = ["Naïve", "Leaky (shift=1)", "Correct (shift=28)"]
scores = [naive_rmsse, leak_rmsse, lgbm_base_rmsse]
colors = ["gray", "tomato", "steelblue"]
fig, ax = plt.subplots(figsize=(7, 3.5))
bars = ax.bar(labels, scores, color=colors)
for bar, s in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
            f"{s:.4f}", ha="center", va="bottom", fontsize=10)
ax.set_ylabel("Val RMSSE"); ax.set_title("Leakage demo: shift=1 vs shift=28")
plt.tight_layout()
"""),
    md("## 5 Hyperparameter sweep\n"
       "Sweep `num_leaves` and `learning_rate` with early stopping."),
    code("""\
from itertools import product

grid = {"num_leaves": [63, 127, 255], "learning_rate": [0.05, 0.1]}
grid_results = {}
for nl, lr in product(grid["num_leaves"], grid["learning_rate"]):
    p = dict(params_base, num_leaves=nl, learning_rate=lr)
    m = lgb.train(p, dtrain, num_boost_round=500,
                  valid_sets=[dval],
                  callbacks=[lgb.early_stopping(50, verbose=False),
                              lgb.log_evaluation(period=999)])
    preds = np.clip(m.predict(X_val_lgb), 0, None).astype(np.float32)
    grid_results[(nl, lr)] = (compute_rmsse_np(val_demand, preds, val_ids, rmsse_norm), m.best_iteration)
    print(f"  leaves={nl:>3}  lr={lr}: RMSSE={grid_results[(nl,lr)][0]:.4f}  "
          f"best_iter={grid_results[(nl,lr)][1]}")
"""),
    code("""\
fig, ax = plt.subplots(figsize=(9, 4))
x     = np.arange(len(grid["num_leaves"])); width = 0.35
for i, lr in enumerate(grid["learning_rate"]):
    rmsse_list = [grid_results[(nl, lr)][0] for nl in grid["num_leaves"]]
    ax.bar(x + i * width - width / 2, rmsse_list, width, label=f"lr={lr}")
ax.set_xticks(x); ax.set_xticklabels([f"leaves={nl}" for nl in grid["num_leaves"]])
ax.axhline(naive_rmsse, color="tomato", ls="--", label=f"Naïve {naive_rmsse:.3f}")
ax.set_ylabel("Val RMSSE"); ax.set_title("LightGBM grid search: num_leaves × lr")
ax.legend(); plt.tight_layout()
"""),
    md("## 6 Best model"),
    code("""\
best_key   = min(grid_results, key=lambda k: grid_results[k][0])
best_nl, best_lr = best_key
best_iters = grid_results[best_key][1]
print(f"Best: leaves={best_nl}  lr={best_lr}  iters={best_iters}  "
      f"RMSSE={grid_results[best_key][0]:.4f}")

params_best = dict(params_base, num_leaves=best_nl, learning_rate=best_lr)
model_best  = lgb.train(params_best, dtrain, num_boost_round=best_iters,
                         callbacks=[lgb.log_evaluation(period=100)])
preds_best  = np.clip(model_best.predict(X_val_lgb), 0, None).astype(np.float32)
best_rmsse  = compute_rmsse_np(val_demand, preds_best, val_ids, rmsse_norm)
print(f"Best model RMSSE: {best_rmsse:.4f}")
"""),
    md("## 7 SHAP"),
    code("""\
import shap

rng5       = np.random.default_rng(3)
shap_idx   = rng5.choice(len(X_val_lgb), 2000, replace=False)
X_shap     = X_val_lgb[shap_idx]

explainer   = shap.TreeExplainer(model_best)
shap_values = explainer.shap_values(X_shap)

shap.summary_plot(shap_values, X_shap, feature_names=feature_cols,
                  max_display=20, show=False)
plt.title("SHAP summary – LightGBM (best model)"); plt.tight_layout()
"""),
    code("""\
top_feat = feature_cols[int(np.abs(shap_values).mean(axis=0).argmax())]
print(f"Top feature: {top_feat}")
shap.dependence_plot(top_feat, shap_values, X_shap, feature_names=feature_cols,
                     interaction_index="auto", show=False)
plt.title(f"SHAP dependence – {top_feat}"); plt.tight_layout()
"""),
    md("## 8 Recursive 28-step forecast sketch\n"
       "In production we don't have future demand — we must recursively predict "
       "one step at a time, using each prediction as the lag for the next."),
    code("""\
def recursive_forecast(model, history_df, feat_cols, horizon=28):
    \"\"\"Sketch: predict horizon days using last available row's features.\"\"\"
    predictions = []
    for _ in range(horizon):
        last_row = history_df.tail(1).select(feat_cols).to_numpy().astype(np.float32)
        pred     = float(np.clip(model.predict(last_row), 0, None)[0])
        predictions.append(pred)
        # In a real system: append pred as new row with updated lag features
    return predictions

# train_tails was saved before deleting train (see LGBM_LOAD cell)
for sid in sample_ids:
    h_df   = train_tails[sid]
    preds_fwd = recursive_forecast(model_best, h_df, feature_cols, horizon=28)
    print(f"  {sid}: {[round(p, 1) for p in preds_fwd[:7]]} ...")
"""),
    md("## 9 Comparison table"),
    code("""\
make_comparison_table({
    "Naïve":                   naive_rmsse,
    "LightGBM (L2 base)":      lgbm_base_rmsse,
    "LightGBM (best hparams)": best_rmsse,
})
"""),
    md("## 10 Scaling Up\n"
       "- `build_base_df(ca_only=False)` loads all 50 states (~65 M rows). "
       "  LightGBM handles this natively via histogram binning.\n"
       "- Add more lags/rolling from `ROLLING_WINDOWS_FULL = [7, 30, 60, 90, 180]`.\n"
       "- WRMSSE weighting (competition_helper.md) for leaderboard scoring.\n"
       "- `objective='quantile'` gives prediction intervals for inventory planning."),
    md("## 11 Where This Model Falls Short\n\n"
       "| Limitation | Why it breaks here |\n"
       "|---|---|\n"
       "| **No temporal structure in features** | Lag/rolling encode history but don't model autocorrelation explicitly. |\n"
       "| **Flat extrapolation** | Cannot extrapolate beyond training feature range. |\n"
       "| **Point forecasts** | Produces mean/median; Tweedie/quantile objectives help but don't give full distributions. |\n"
       "| **Retraining cost** | Updating requires full re-fit or warm-starting each day. |"),
]

# ─────────────────────────────────────────────────────────────────────────────
write_nb("01_linear_regression.ipynb",  nb01)
write_nb("02_decision_trees.ipynb",     nb02)
write_nb("03_random_forests.ipynb",     nb03)
write_nb("04_gradient_boosting.ipynb",  nb04)
write_nb("05_lightgbm.ipynb",           nb05)
print("All notebooks written.")
