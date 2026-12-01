import pandas as pd
import numpy as np

PARAM_SPACE = {
    "len_long": (60, 220, "int"),
    "len_short": (10, 40, "int"),
    "atr_len": (7, 28, "int"),
    "pull_atr": (0.3, 2.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, len_long, len_short, atr_len, pull_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(len_long, min_periods=len_long).mean()
    sma_short = close.rolling(len_short, min_periods=len_short).mean()

    half = max(len_long // 2, 1)
    sma_long_ref = sma_long.shift(half)
    slope_long = sma_long - sma_long_ref

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    eps = 1e-9
    pullback_atr = (sma_short - close) / (atr + eps)
    bar_upper_half = (close - low) / (high - low + eps)

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_short"] = sma_short
    out["slope_long"] = slope_long
    out["atr"] = atr
    out["pullback_atr"] = pullback_atr
    out["bar_upper_half"] = bar_upper_half
    return out


def generate_signals(df, len_long, len_short, atr_len, pull_atr, hold_max):
    ind = indicators(df, len_long, len_short, atr_len, pull_atr, hold_max)

    close = df["close"]
    prev_close = close.shift(1)

    uptrend_struct = (close > ind["sma_long"]) & (ind["slope_long"] > 0)
    pulled_back = ind["pullback_atr"] >= pull_atr
    stopped_falling = (close > prev_close) | (ind["bar_upper_half"] >= 0.5)

    valid = (
        ind["sma_long"].notna()
        & ind["sma_short"].notna()
        & ind["atr"].notna()
        & ind["slope_long"].notna()
    )

    entries = uptrend_struct & pulled_back & stopped_falling & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    sma_short_vals = ind["sma_short"].to_numpy()
    sma_long_vals = ind["sma_long"].to_numpy()
    entries_vals = entries.to_numpy()

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i
            continue

        if in_position:
            recovered = (not np.isnan(sma_short_vals[i])) and (
                close_vals[i] >= sma_short_vals[i]
            )
            structure_broken = (not np.isnan(sma_long_vals[i])) and (
                close_vals[i] < sma_long_vals[i]
            )
            time_out = (i - entry_idx) >= hold_max

            if recovered or structure_broken or time_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits