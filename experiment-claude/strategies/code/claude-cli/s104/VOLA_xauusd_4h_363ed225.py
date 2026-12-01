import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback": (20, 120, "int"),
    "quantile_thr": (0.1, 0.5, "float"),
    "trend_n": (20, 100, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, atr_n, lookback, quantile_thr, trend_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_threshold = atr.rolling(lookback, min_periods=lookback).quantile(quantile_thr)
    ma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    prev_max10 = close.rolling(10, min_periods=10).max().shift(1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_threshold": atr_threshold,
            "ma_trend": ma_trend,
            "prev_max10": prev_max10,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, lookback, quantile_thr, trend_n, hold_bars):
    ind = indicators(df, atr_n, lookback, quantile_thr, trend_n, hold_bars)
    close = df["close"]

    atr = ind["atr"]
    atr_threshold = ind["atr_threshold"]
    ma_trend = ind["ma_trend"]
    prev_max10 = ind["prev_max10"]

    contraction = atr < atr_threshold
    uptrend = close > ma_trend
    pullback = close < prev_max10

    entries = (contraction & uptrend & pullback).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)
    entry_positions = np.where(entries.values, idx_arr, np.nan)
    last_entry_idx = pd.Series(entry_positions, index=df.index).ffill().values

    has_entry = ~np.isnan(last_entry_idx)
    bars_since_entry = idx_arr - last_entry_idx

    time_exit = has_entry & (bars_since_entry >= hold_bars)
    trend_exit = has_entry & (close < ma_trend).fillna(False).values

    exits = pd.Series(time_exit | trend_exit, index=df.index).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits