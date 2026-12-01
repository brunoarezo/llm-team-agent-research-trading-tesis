import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "wick_frac": (0.3, 0.8, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, lookback, wick_frac, hold_bars):
    low = df["low"]
    high = df["high"]
    open_ = df["open"]
    close = df["close"]

    prior_low = low.shift(1).rolling(lookback).min()
    prior_high = high.shift(1).rolling(lookback).max()

    range_hl = (high - low).replace(0, np.nan)
    lower_wick = (np.minimum(open_, close) - low)
    wick_ratio = lower_wick / range_hl

    broke_low = low < prior_low
    recovered = close > prior_low

    out = pd.DataFrame(index=df.index)
    out["prior_low"] = prior_low
    out["prior_high"] = prior_high
    out["wick_ratio"] = wick_ratio
    out["broke_low"] = broke_low.astype(float)
    out["recovered"] = recovered.astype(float)
    return out


def generate_signals(df, lookback, wick_frac, hold_bars):
    ind = indicators(df, lookback, wick_frac, hold_bars)

    entries = (
        (ind["broke_low"] > 0)
        & (ind["recovered"] > 0)
        & (ind["wick_ratio"] >= wick_frac)
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    high_vals = df["high"].to_numpy()
    low_vals = df["low"].to_numpy()
    close_vals = df["close"].to_numpy()
    target_vals = ind["prior_high"].to_numpy()

    for pos in entry_positions:
        entry_close = close_vals[pos]
        entry_low = low_vals[pos]
        target = target_vals[pos]
        stop_hit = False
        exit_pos = min(pos + hold_bars, n - 1)

        for j in range(pos + 1, n):
            if close_vals[j] < entry_low:
                exit_pos = j
                stop_hit = True
                break
            if not np.isnan(target) and high_vals[j] >= target:
                exit_pos = j
                break
            if j - pos >= hold_bars:
                exit_pos = j
                break
        else:
            exit_pos = n - 1

        exits.iloc[exit_pos] = True

    return entries, exits