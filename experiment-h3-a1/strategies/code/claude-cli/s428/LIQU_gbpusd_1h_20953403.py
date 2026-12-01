import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_atr_mult": (0.05, 1.0, "float"),
    "atr_len": (10, 300, "int"),
    "hold_bars": (1, 48, "int"),
    "fill_frac": (0.1, 1.0, "float"),
}


def indicators(df, gap_atr_mult, atr_len, hold_bars, fill_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    dt = df.index.to_series().diff()
    is_week_open = (dt > pd.Timedelta(hours=24)).fillna(False)

    gap_size = prev_close - open_
    gap_size_week = gap_size.where(is_week_open)

    target_price = prev_close - (1.0 - fill_frac) * gap_size_week

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_week_open"] = is_week_open.astype(float)
    out["gap_size"] = gap_size_week
    out["target_price"] = target_price
    return out


def generate_signals(df, gap_atr_mult, atr_len, hold_bars, fill_frac):
    ind = indicators(df, gap_atr_mult, atr_len, hold_bars, fill_frac)
    atr = ind["atr"]
    is_week_open = ind["is_week_open"] > 0.5
    gap_size = ind["gap_size"]
    target_price = ind["target_price"]

    entries = (
        is_week_open & gap_size.notna() & (gap_size > gap_atr_mult * atr)
    ).fillna(False)

    n = len(df)
    idx_arr = np.arange(n, dtype=float)
    close_vals = df["close"].values

    entry_pos_raw = np.where(entries.values, idx_arr, np.nan)
    entry_pos_s = pd.Series(entry_pos_raw, index=df.index).ffill(limit=int(hold_bars))

    target_raw = np.where(entries.values, target_price.values, np.nan)
    target_s = pd.Series(target_raw, index=df.index).ffill(limit=int(hold_bars))

    has_open = ~entry_pos_s.isna()
    bars_since = idx_arr - entry_pos_s.values

    exit_time = has_open.values & (bars_since == hold_bars)
    exit_price = has_open.values & (bars_since >= 1) & (close_vals >= target_s.values)

    exits = pd.Series(exit_time | exit_price, index=df.index) & (~entries)

    return entries, exits