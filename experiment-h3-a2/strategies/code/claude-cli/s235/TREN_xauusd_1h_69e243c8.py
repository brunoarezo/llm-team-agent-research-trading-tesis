import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (30, 150, "int"),
    "lookback": (10, 40, "int"),
    "pull_max": (1.0, 4.0, "float"),
    "contr_mult": (0.4, 1.3, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_len, lookback, pull_max, contr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_len).mean()
    sma_ref = sma.shift(max(int(ma_len / 4), 1))
    sma_slope = sma - sma_ref

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            prev_high - prev_low,
            (prev_high - prev_close).abs(),
            (prev_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    rolling_high = high.shift(1).rolling(lookback).max()
    pullback = (rolling_high - close) / atr.replace(0, np.nan)

    bar_range = (high.shift(1) - low.shift(1))
    contraction_ratio = bar_range / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_slope"] = sma_slope
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["pullback_atr"] = pullback
    out["contraction_ratio"] = contraction_ratio
    return out


def generate_signals(df, ma_len, lookback, pull_max, contr_mult, hold_max):
    close = df["close"]
    ind = indicators(df, ma_len, lookback, pull_max, contr_mult, hold_max)

    trend_up = (close > ind["sma"]) & (ind["sma_slope"] > 0)
    shallow_pullback = (ind["pullback_atr"] >= 0.2) & (ind["pullback_atr"] <= pull_max)
    contracted_bar = ind["contraction_ratio"] < contr_mult

    raw_entry = trend_up & shallow_pullback & contracted_bar
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_target = np.nan

    close_vals = close.values
    sma_vals = ind["sma"].values
    rolling_high_vals = ind["rolling_high"].values
    raw_entry_vals = raw_entry.values

    n = len(df)
    for i in range(n):
        if not in_position:
            if i > 0 and raw_entry_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                target = rolling_high_vals[i - 1]
                entry_target = target if not np.isnan(target) else np.inf
        else:
            bars_in_trade += 1
            c = close_vals[i]
            s = sma_vals[i]
            hit_target = (not np.isnan(entry_target)) and c > entry_target
            invalidated = (not np.isnan(s)) and c < s
            timed_out = bars_in_trade >= hold_max

            if hit_target or invalidated or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_target = np.nan

    return entries, exits