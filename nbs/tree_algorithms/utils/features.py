"""
Lag, rolling, price, and calendar feature engineering for M5.

CRITICAL constraint: all demand-derived features must use shift >= 28.
shift(28).rolling_mean(7) at day d uses demand from [d-35, d-29] -- all
before the 28-day forecast horizon. Zero leakage.

Performance: Polars .over("id") runs in parallel using Arrow SIMD kernels,
~10x faster than pandas groupby.transform.
"""

import polars as pl

SHIFT_DAY = 28
LAG_DAYS  = [28, 35]
ROLLING_WINDOWS      = [7, 30]
ROLLING_WINDOWS_FULL = [7, 30, 60, 90, 180]


# ---------------------------------------------------------------------------
# Lag features
# ---------------------------------------------------------------------------

def add_lag_features(
    df: pl.DataFrame,
    lags: list = LAG_DAYS,
    allow_leakage: bool = False,
) -> pl.DataFrame:
    """
    Create lag features.

    Requires df sorted by ["id", "d_num"] for correct per-series shift.
    allow_leakage: set True ONLY for the leakage-demo cell in notebook 05.
    """
    exprs = [
        pl.col("demand").shift(lag).over("id").alias(f"lag_t{lag}")
        for lag in lags if allow_leakage or lag >= SHIFT_DAY
    ]
    return df.with_columns(exprs) if exprs else df


# ---------------------------------------------------------------------------
# Rolling statistics
# ---------------------------------------------------------------------------

def add_rolling_features(
    df: pl.DataFrame,
    windows: list = ROLLING_WINDOWS,
    shift: int = SHIFT_DAY,
) -> pl.DataFrame:
    """
    Rolling mean: shift(28).rolling_mean(w).over("id").

    At day d this uses demand from [d-28-w+1, d-28] -- fully before horizon.
    """
    exprs = [
        pl.col("demand")
        .shift(shift)
        .rolling_mean(window_size=win)
        .over("id")
        .alias(f"rmean_t{win}")
        for win in windows
    ]
    return df.with_columns(exprs) if exprs else df


# ---------------------------------------------------------------------------
# Price features
# ---------------------------------------------------------------------------

def add_price_features(df: pl.DataFrame) -> pl.DataFrame:
    """Price momentum, volatility, normalisation (no lag -- price is known)."""
    if "sell_price" not in df.columns:
        return df
    return df.with_columns([
        (
            pl.col("sell_price").diff(1).over("id")
            / pl.col("sell_price").shift(1).over("id")
        ).alias("price_change_t1"),
        pl.col("sell_price")
        .rolling_std(window_size=7)
        .over("id")
        .alias("rolling_price_std_t7"),
        (pl.col("sell_price") / pl.col("sell_price").max().over("id")).alias("price_norm"),
    ])


# ---------------------------------------------------------------------------
# Calendar features
# ---------------------------------------------------------------------------

def add_calendar_features(df: pl.DataFrame) -> pl.DataFrame:
    """Extract temporal features from the calendar date column."""
    if "date" not in df.columns:
        return df
    return df.with_columns([
        pl.col("date").dt.year().cast(pl.Int16).alias("year"),
        pl.col("date").dt.quarter().cast(pl.Int8).alias("quarter"),
        pl.col("date").dt.month().cast(pl.Int8).alias("month"),
        pl.col("date").dt.week().cast(pl.Int8).alias("week"),
        pl.col("date").dt.day().cast(pl.Int8).alias("day"),
        pl.col("date").dt.weekday().cast(pl.Int8).alias("dayofweek"),
        (pl.col("date").dt.weekday() >= 5).cast(pl.Int8).alias("is_weekend"),
        (pl.col("date").dt.day() == 1).cast(pl.Int8).alias("is_month_start"),
        pl.col("date").dt.day().is_between(28, 31).cast(pl.Int8).alias("is_month_end"),
    ])


# ---------------------------------------------------------------------------
# Full feature pipeline
# ---------------------------------------------------------------------------

def build_features(
    df: pl.DataFrame,
    lags: list = LAG_DAYS,
    rolling_windows: list = ROLLING_WINDOWS,
    add_price: bool = True,
    add_calendar: bool = True,
) -> pl.DataFrame:
    """Sort by (id, d_num) then add all feature groups."""
    df = df.sort(["id", "d_num"])
    df = add_lag_features(df, lags=lags)
    df = add_rolling_features(df, windows=rolling_windows)
    if add_price:
        df = add_price_features(df)
    if add_calendar:
        df = add_calendar_features(df)
    return df


# ---------------------------------------------------------------------------
# Feature column helper
# ---------------------------------------------------------------------------

def get_feature_cols(df: pl.DataFrame, drop_cols=None) -> list:
    """Return feature column names excluding target and metadata."""
    exclude = {"demand", "id", "d", "date", "wm_yr_wk", "d_num"}
    if drop_cols:
        exclude.update(drop_cols)
    return [c for c in df.columns if c not in exclude]
