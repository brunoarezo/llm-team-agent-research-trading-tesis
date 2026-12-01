import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 100, "int"),
    "atr_n": (7, 28, "int"),
    "pull_lo": (0.1, 1.2, "float"),
    "pull_hi": (1.0, 3.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, trend_n, atr_n, pull_lo, pull_hi, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    half_len = max(2, trend_n // 4)

    sma_trend = close.rolling(trend_n).mean()
    sma_trend_prev = sma_trend.shift(half_len)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    recent_high = high.rolling(half_len).max()
    recent_low = low.rolling(half_len).min()

    pullback_atr = (recent_high - close) / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_prev"] = sma_trend_prev
    out["atr"] = atr
    out["recent_high"] = recent_high
    out["recent_low"] = recent_low
    out["pullback_atr"] = pullback_atr
    return out


def generate_signals(df, trend_n, atr_n, pull_lo, pull_hi, hold_max):
    ind = indicators(df, trend_n, atr_n, pull_lo, pull_hi, hold_max)
    close = df["close"]

    lo = min(pull_lo, pull_hi)
    hi = max(pull_lo, pull_hi)

    trend_up = ind["sma_trend"] > ind["sma_trend_prev"]
    above_sma = close > ind["sma_trend"]
    pullback_ok = (ind["pullback_atr"] >= lo) & (ind["pullback_atr"] <= hi)

    raw_entry = (trend_up & above_sma & pullback_ok).fillna(False).to_numpy()
    struct_exit = ((close < ind["sma_trend"]) | (close < ind["recent_low"])).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            if struct_exit[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_bar = -1
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_bar = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits