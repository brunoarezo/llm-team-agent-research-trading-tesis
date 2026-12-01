import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct": (0.05, 0.35, "float"),
    "lookback": (50, 300, "int"),
    "trend_ma": (50, 300, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, pct, lookback, trend_ma, hold_max):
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

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_threshold = atr.rolling(lookback, min_periods=lookback).quantile(pct)
    atr_median = atr.rolling(lookback, min_periods=lookback).median()
    trend_sma = close.rolling(trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "atr_threshold": atr_threshold,
            "atr_median": atr_median,
            "trend_sma": trend_sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, pct, lookback, trend_ma, hold_max):
    ind = indicators(df, atr_n, pct, lookback, trend_ma, hold_max)
    atr = ind["atr"]
    atr_threshold = ind["atr_threshold"]
    atr_median = ind["atr_median"]
    trend_sma = ind["trend_sma"]
    close = df["close"]

    uptrend = close > trend_sma
    contraction = atr < atr_threshold

    entries = (contraction & uptrend).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)
    entry_positions = np.where(entries.values, idx_arr, -1)
    last_entry = pd.Series(entry_positions, index=df.index).replace(-1, np.nan).ffill()
    bars_since_entry = idx_arr - last_entry.values
    hold_exit = (bars_since_entry >= hold_max) & last_entry.notna().values
    hold_exit = pd.Series(hold_exit, index=df.index)

    vol_exit = (atr > atr_median).fillna(False)
    trend_exit = (~uptrend).fillna(False)

    exits = (vol_exit | trend_exit | hold_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits