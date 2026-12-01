import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 100, "int"),
    "pull_n": (5, 20, "int"),
    "pull_atr": (0.3, 2.0, "float"),
    "atr_n": (7, 21, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, trend_n, pull_n, pull_atr, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n).mean()
    half = max(int(trend_n / 2), 1)
    sma_trend_ref = sma_trend.shift(half)
    sma_trend_slope = sma_trend - sma_trend_ref

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Máximo de las pull_n barras PREVIAS a la actual (excluye la barra actual)
    rolling_max_prev = high.shift(1).rolling(pull_n).max()

    pullback_dist = rolling_max_prev - close
    pullback_dist_atr = pullback_dist / atr

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_slope"] = sma_trend_slope
    out["atr"] = atr
    out["rolling_max_prev"] = rolling_max_prev
    out["pullback_dist_atr"] = pullback_dist_atr
    return out


def generate_signals(df, trend_n, pull_n, pull_atr, atr_n, hold_max):
    close = df["close"]
    ind = indicators(df, trend_n, pull_n, pull_atr, atr_n, hold_max)

    trend_up = (close > ind["sma_trend"]) & (ind["sma_trend_slope"] > 0)
    pullback = ind["pullback_dist_atr"] >= pull_atr
    bounce = close > close.shift(1)

    entries_raw = trend_up & pullback & bounce
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_target = np.nan
    close_vals = close.values
    sma_vals = ind["sma_trend"].values
    rmax_vals = ind["rolling_max_prev"].values
    entries_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_target = rmax_vals[i]
        else:
            c = close_vals[i]
            s = sma_vals[i]
            hit_target = (not np.isnan(entry_target)) and (c > entry_target)
            carry_broken = (not np.isnan(s)) and (c < s)
            held_too_long = (i - entry_idx) >= hold_max

            if hit_target or carry_broken or held_too_long:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_target = np.nan

    return entries, exits