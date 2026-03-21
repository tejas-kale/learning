"""
Evaluation utilities for M5: RMSSE, naive baseline, and comparison table.

Metric (competition_info.md):
  RMSSE_i = sqrt( MSE_i / sigma2_i )
  sigma2_i = mean of squared first-differences of training demand
  M5 score = weighted mean of RMSSE_i  (weight = total training demand)

Two APIs:
  Polars-native: compute_rmsse(train_df, val_df, pred_col)   – allocates Polars memory
  Numpy-only:    precompute_rmsse_norm(train_df) + compute_rmsse_np(y_true, y_pred, ids, norm)
                 – no Polars after precompute; safe for tight-memory loops
"""

import numpy as np
import polars as pl


def _to_pl(df) -> pl.DataFrame:
    """Convert pandas DataFrame to Polars if necessary."""
    if isinstance(df, pl.DataFrame):
        return df
    return pl.from_pandas(df)


# ---------------------------------------------------------------------------
# Aggregate RMSSE (vectorised)
# ---------------------------------------------------------------------------

def compute_rmsse(
    train_df,
    val_df,
    pred_col: str = "pred",
    id_col: str = "id",
    demand_col: str = "demand",
) -> float:
    """
    Weighted-average RMSSE across all series.

    train_df : long-format training data with [id_col, demand_col, d_num]
    val_df   : long-format validation data with [id_col, demand_col, pred_col]
    """
    train_df = _to_pl(train_df)
    val_df   = _to_pl(val_df)

    sort_cols = [id_col, "d_num"] if "d_num" in train_df.columns else [id_col]

    # sigma^2 per series: mean of squared first-differences of training demand
    sigma2 = (
        train_df.sort(sort_cols)
        .with_columns(
            pl.col(demand_col).cast(pl.Float64).diff(1).over(id_col).alias("_diff")
        )
        .group_by(id_col)
        .agg(
            (pl.col("_diff") ** 2).mean().fill_nan(1.0).fill_null(1.0).alias("sigma2")
        )
        .with_columns(
            pl.when(pl.col("sigma2") == 0)
            .then(pl.lit(1.0))
            .otherwise(pl.col("sigma2"))
            .alias("sigma2")
        )
    )

    # weights: total training demand per series
    weights = train_df.group_by(id_col).agg(
        pl.col(demand_col).cast(pl.Float64).sum().alias("weight")
    )

    # MSE per series on validation set
    mse = (
        val_df
        .with_columns(
            (
                (pl.col(demand_col).cast(pl.Float64) - pl.col(pred_col).cast(pl.Float64)) ** 2
            ).alias("_sq")
        )
        .group_by(id_col)
        .agg(pl.col("_sq").mean().alias("mse"))
    )

    result = (
        mse
        .join(sigma2, on=id_col, how="left")
        .join(weights, on=id_col, how="left")
        .with_columns(
            (pl.col("mse") / pl.col("sigma2").fill_null(1.0)).sqrt().alias("rmsse")
        )
    )

    total_w = float(result["weight"].fill_null(0.0).sum())
    if total_w == 0:
        return float(result["rmsse"].mean())
    return float((result["rmsse"] * result["weight"].fill_null(0.0)).sum() / total_w)


# ---------------------------------------------------------------------------
# Naive baseline (repeat last 28 training days)
# ---------------------------------------------------------------------------

def naive_forecast(
    train_df,
    val_df,
    id_col: str = "id",
    demand_col: str = "demand",
) -> pl.DataFrame:
    """
    Repeat the last 28 training days as the forecast for each series.

    Returns val_df with an added 'pred' column (Polars DataFrame).
    """
    train_df = _to_pl(train_df)
    val_df   = _to_pl(val_df)

    VAL_DAYS = 28
    split_d  = int(train_df["d_num"].max())

    # Last 28 training days, mapped to rank 0..27
    last28 = (
        train_df
        .filter(pl.col("d_num") > split_d - VAL_DAYS)
        .with_columns(
            (pl.col("d_num") - (split_d - VAL_DAYS + 1)).cast(pl.Int16).alias("_rank")
        )
        .select([id_col, "_rank", pl.col(demand_col).alias("pred")])
    )

    # Validation rows mapped to rank 0..27 (cyclically, if val > 28 days)
    val_base = int(val_df["d_num"].min())
    v = (
        val_df
        .with_columns(
            ((pl.col("d_num") - val_base) % VAL_DAYS).cast(pl.Int16).alias("_rank")
        )
        .join(last28.select([id_col, "_rank", "pred"]), on=[id_col, "_rank"], how="left")
        .with_columns(pl.col("pred").fill_null(0.0).clip(lower_bound=0.0))
        .drop("_rank")
    )
    return v


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def make_comparison_table(results: dict) -> pl.DataFrame:
    """Build a sorted model comparison DataFrame from {model_name: rmsse}."""
    df = pl.DataFrame({
        "Model": list(results.keys()),
        "RMSSE": [float(v) for v in results.values()],
    }).sort("RMSSE")

    naive_key = next((k for k in results if k.lower().startswith("na")), None)
    if naive_key is not None:
        naive_val = float(results[naive_key])
        df = df.with_columns(
            ((pl.col("RMSSE") - naive_val) / naive_val * 100).round(1).alias("vs Naive (%)")
        )
    return df


# ---------------------------------------------------------------------------
# Convenience evaluate wrapper
# ---------------------------------------------------------------------------

def evaluate(
    model,
    train_df,
    val_df,
    feature_cols: list,
    id_col: str = "id",
    demand_col: str = "demand",
    clip_min: float = 0.0,
) -> float:
    """Predict on val_df features, clip, and compute RMSSE."""
    vd = _to_pl(val_df)
    X_val = vd.select(feature_cols).to_numpy().astype(np.float32)
    preds = np.clip(model.predict(X_val), clip_min, None).astype(np.float32)
    cols = [id_col, demand_col] + (["d_num"] if "d_num" in vd.columns else [])
    v = vd.select(cols).with_columns(pl.Series("pred", preds))
    return compute_rmsse(_to_pl(train_df), v, pred_col="pred",
                         id_col=id_col, demand_col=demand_col)


# ---------------------------------------------------------------------------
# Memory-efficient RMSSE: precompute from Polars once, evaluate with numpy
# ---------------------------------------------------------------------------

def precompute_rmsse_norm(
    train_df,
    id_col: str = "id",
    demand_col: str = "demand",
) -> dict:
    """Precompute per-series sigma² and weight from train_df (one-time Polars call).

    Returns a small dict:
        { "sigma2": {series_id: float}, "weight": {series_id: float} }
    Pass the result to compute_rmsse_np() for zero-Polars RMSSE in tight loops.
    """
    train_df = _to_pl(train_df)
    sort_cols = [id_col, "d_num"] if "d_num" in train_df.columns else [id_col]

    sigma2_df = (
        train_df.sort(sort_cols)
        .with_columns(
            pl.col(demand_col).cast(pl.Float64).diff(1).over(id_col).alias("_d")
        )
        .group_by(id_col)
        .agg(
            (pl.col("_d") ** 2).mean().fill_nan(1.0).fill_null(1.0).alias("sigma2")
        )
        .with_columns(
            pl.when(pl.col("sigma2") == 0).then(1.0).otherwise(pl.col("sigma2")).alias("sigma2")
        )
    )

    weight_df = train_df.group_by(id_col).agg(
        pl.col(demand_col).cast(pl.Float64).sum().alias("weight")
    )

    norm_df = sigma2_df.join(weight_df, on=id_col, how="left")

    ids   = norm_df[id_col].to_list()
    s2    = norm_df["sigma2"].to_list()
    wt    = norm_df["weight"].to_list()

    return {
        "sigma2":  dict(zip(ids, s2)),
        "weight":  dict(zip(ids, wt)),
    }


def compute_rmsse_np(
    y_true,
    y_pred,
    series_ids,
    norm: dict,
) -> float:
    """Compute weighted-average RMSSE using numpy only (no Polars).

    y_true, y_pred : array-like (n_val,)   – ground truth and predictions
    series_ids     : array-like (n_val,)   – series ID for each row
    norm           : dict from precompute_rmsse_norm()
    """
    y_true     = np.asarray(y_true,     dtype=np.float64)
    y_pred     = np.asarray(y_pred,     dtype=np.float64)
    series_ids = np.asarray(series_ids)

    uniq, inv  = np.unique(series_ids, return_inverse=True)

    sq       = (y_true - y_pred) ** 2
    mse_arr  = np.zeros(len(uniq), dtype=np.float64)
    cnt_arr  = np.zeros(len(uniq), dtype=np.int64)
    np.add.at(mse_arr, inv, sq)
    np.add.at(cnt_arr, inv, 1)
    mse_arr /= np.maximum(cnt_arr, 1)

    sigma2_arr = np.array([norm["sigma2"].get(sid, 1.0) for sid in uniq])
    weight_arr = np.array([norm["weight"].get(sid, 1.0) for sid in uniq])

    rmsse_arr  = np.sqrt(mse_arr / np.where(sigma2_arr > 0, sigma2_arr, 1.0))

    total_w = float(np.sum(weight_arr))
    if total_w <= 0:
        return float(np.mean(rmsse_arr))
    return float(np.dot(rmsse_arr, weight_arr) / total_w)
