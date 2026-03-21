"""
Data loading, melting, memory reduction, subsetting, and merges for M5.

Polars-native implementation:
- scan_csv for lazy CA-only loading (3-4x faster, ~3x less peak memory)
- unpivot (Polars >= 0.20) replaces pd.melt
- Arrow columnar format: int8/int16/float32 columns stay compact
- All functions return new Polars DataFrames (immutable operations)
"""

import gc
import polars as pl

DATA_DIR = "../data"

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

# Columns that become integer-coded for sklearn / LightGBM
CAT_COLS = [
    "item_id", "dept_id", "cat_id", "store_id", "state_id",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
]

CAL_KEEP = [
    "d", "date", "wm_yr_wk", "wday", "month", "year",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
    "snap_CA", "snap_TX", "snap_WI",
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_sales(
    data_dir: str = DATA_DIR,
    file: str = "sales_train_validation.csv",
    state_id=None,
    min_d: int = 0,
) -> pl.DataFrame:
    """Load wide-format sales via lazy scan. state_id pre-filters rows; min_d
    restricts day columns, cutting I/O 3-4x."""
    header = pl.read_csv(f"{data_dir}/{file}", n_rows=0)
    d_cols = [c for c in header.columns if c.startswith("d_")]
    if min_d > 0:
        d_cols = [c for c in d_cols if int(c[2:]) >= min_d]
    keep = ID_COLS + d_cols
    q = pl.scan_csv(f"{data_dir}/{file}").select(keep)
    if state_id:
        q = q.filter(pl.col("state_id") == state_id)
    return q.collect()


def load_calendar(data_dir: str = DATA_DIR) -> pl.DataFrame:
    """Load calendar; parse dates; downcast Int64 columns; fill event nulls."""
    cal = pl.read_csv(f"{data_dir}/calendar.csv", columns=CAL_KEEP)
    cal = cal.with_columns([
        pl.col("date").str.to_date("%Y-%m-%d"),
        pl.col("wm_yr_wk").cast(pl.Int32),   # saves 50 MB after join
        pl.col("wday").cast(pl.Int8),
        pl.col("month").cast(pl.Int8),
        pl.col("year").cast(pl.Int16),
        pl.col("snap_CA").cast(pl.Int8),
        pl.col("snap_TX").cast(pl.Int8),
        pl.col("snap_WI").cast(pl.Int8),
    ])
    event_cols = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]
    cal = cal.with_columns([pl.col(c).fill_null("none") for c in event_cols])
    return cal


def load_prices(data_dir: str = DATA_DIR, state_id=None) -> pl.DataFrame:
    """Load sell prices; cast join keys to Categorical so they match the melted
    sales DataFrame (avoids SchemaError on store_id / item_id joins)."""
    q = pl.scan_csv(f"{data_dir}/sell_prices.csv")
    if state_id:
        q = q.filter(pl.col("store_id").str.starts_with(state_id))
    prices = q.collect()
    return prices.with_columns([
        pl.col("store_id").cast(pl.Categorical),
        pl.col("item_id").cast(pl.Categorical),
        pl.col("wm_yr_wk").cast(pl.Int32),   # match calendar's wm_yr_wk dtype
        pl.col("sell_price").cast(pl.Float32),
    ])


# ---------------------------------------------------------------------------
# Wide-to-long pivot
# ---------------------------------------------------------------------------

def melt_sales(sales: pl.DataFrame) -> pl.DataFrame:
    """
    Convert wide-format sales to long format (one row per item-day).

    String ID columns are cast to Categorical BEFORE unpivot — this cuts
    memory from ~900 MB to ~260 MB on the CA subset (string bytes stored once;
    each of the 13 M rows only holds a compact UInt8/16/32 code).
    """
    str_id_cols = [c for c in ID_COLS if c in sales.columns
                   and sales[c].dtype == pl.String]
    if str_id_cols:
        sales = sales.with_columns([pl.col(c).cast(pl.Categorical) for c in str_id_cols])

    d_cols = [c for c in sales.columns if c.startswith("d_")]
    df = sales.unpivot(
        on=d_cols, index=ID_COLS, variable_name="d", value_name="demand"
    )
    df = df.with_columns([
        pl.col("d").str.slice(2).cast(pl.Int16).alias("d_num"),
        pl.col("demand").cast(pl.Int16),
    ])
    return df


# ---------------------------------------------------------------------------
# Release date filtering (kyakovlev/m5-simple-fe)
# ---------------------------------------------------------------------------

def filter_release_dates(df: pl.DataFrame, prices: pl.DataFrame) -> pl.DataFrame:
    """Remove pre-launch zeros (inventory absence != zero demand)."""
    release = prices.group_by(["store_id", "item_id"]).agg(
        pl.col("wm_yr_wk").min().alias("release_wk")
    )
    return (
        df.join(release, on=["store_id", "item_id"], how="left")
        .filter(pl.col("wm_yr_wk") >= pl.col("release_wk"))
        .drop("release_wk")
    )


# ---------------------------------------------------------------------------
# Merges
# ---------------------------------------------------------------------------

def merge_calendar(df: pl.DataFrame, cal: pl.DataFrame) -> pl.DataFrame:
    """Join calendar; cast event strings to Categorical; drop the 'd' string col
    (d_num is kept — d is no longer needed after the join)."""
    event_cols = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]
    cal = cal.with_columns([pl.col(c).cast(pl.Categorical) for c in event_cols])
    return df.join(cal, on="d", how="left").drop("d")


def merge_prices(df: pl.DataFrame, prices: pl.DataFrame) -> pl.DataFrame:
    return df.join(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")


# ---------------------------------------------------------------------------
# Categorical encoding
# ---------------------------------------------------------------------------

def encode_categoricals(df: pl.DataFrame) -> pl.DataFrame:
    """Convert CAT_COLS to int16 category codes (0-based, LightGBM-compatible)."""
    exprs = [
        pl.col(c).cast(pl.Categorical).to_physical().cast(pl.Int16)
        for c in CAT_COLS if c in df.columns
    ]
    return df.with_columns(exprs) if exprs else df


# ---------------------------------------------------------------------------
# Master pipeline
# ---------------------------------------------------------------------------

def build_base_df(
    data_dir: str = DATA_DIR,
    ca_only: bool = True,
    last_n_years: int = 3,
    filter_release: bool = True,
) -> pl.DataFrame:
    """
    End-to-end Polars pipeline: lazy-scan -> unpivot -> join calendar ->
    join prices -> release-date filter.
    """
    state = "CA" if ca_only else None
    header = pl.read_csv(f"{data_dir}/sales_train_validation.csv", n_rows=0)
    all_d = [c for c in header.columns if c.startswith("d_")]
    max_d = max(int(c[2:]) for c in all_d)
    min_d = max(0, max_d - 365 * last_n_years) if last_n_years else 0

    sales  = load_sales(data_dir, min_d=min_d, state_id=state)
    cal    = load_calendar(data_dir)
    prices = load_prices(data_dir, state_id=state)

    df = melt_sales(sales);     del sales;  gc.collect()
    df = merge_calendar(df, cal); del cal;  gc.collect()
    df = merge_prices(df, prices)
    if filter_release:
        df = filter_release_dates(df, prices)
    del prices; gc.collect()
    return df


# ---------------------------------------------------------------------------
# Train/validation split
# ---------------------------------------------------------------------------

VAL_DAYS = 28


def time_split(df: pl.DataFrame, val_days: int = VAL_DAYS):
    """Time-based split. Validation = last val_days. NEVER random."""
    split_d = int(df["d_num"].max()) - val_days
    return (
        df.filter(pl.col("d_num") <= split_d),
        df.filter(pl.col("d_num") > split_d),
    )
