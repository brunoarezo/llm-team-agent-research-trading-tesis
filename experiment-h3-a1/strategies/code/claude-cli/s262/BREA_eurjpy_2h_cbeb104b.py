import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "comp_pct": (0.05, 0.5, "float"),
    "range_n": (5, 50, "int"),
    "exit_ma": (5, 50, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, comp_pct, range_n, exit_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_threshold = atr.rolling(window=250, min_periods=250).quantile(comp_pct)
    range_high = high.rolling(window=range_n, min_periods=range_n).max().shift(1)
    exit_ma_series = close.rolling(window=exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "atr_threshold": atr_threshold,
            "range_high": range_high,
            "exit_ma": exit_ma_series,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, comp_pct, range_n, exit_ma, hold_max):
    ind = indicators(df, atr_n, comp_pct, range_n, exit_ma, hold_max)
    close = df["close"]

    compression = ind["atr"] < ind["atr_threshold"]
    breakout = compression & (close > ind["range_high"])

    prev_breakout = breakout.shift(1).fillna(False)
    prev_close = close.shift(1)
    confirmation = close > prev_close

    entries = (prev_breakout & confirmation).fillna(False).astype(bool)

    n = len(df)
    idx_arr = np.arange(n)
    entry_idx = pd.Series(np.where(entries.values, idx_arr, np.nan), index=df.index)
    last_entry_idx = entry_idx.ffill()
    have_entry = ~np.isnan(last_entry_idx.values)
    bars_since_entry = idx_arr - np.where(have_entry, last_entry_idx.values, 0)
    hold_exit = have_entry & (bars_since_entry >= hold_max)

    ma_exit = (close < ind["exit_ma"]).fillna(False).values

    exits = pd.Series(ma_exit | hold_exit, index=df.index).fillna(False).astype(bool)

    return entries, exits