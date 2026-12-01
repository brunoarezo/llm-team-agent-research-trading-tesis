import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ch_len": (10, 100, "int"),
    "look": (100, 800, "int"),
    "pct": (0.05, 0.45, "float"),
    "exit_len": (5, 40, "int"),
    "max_hold": (10, 150, "int"),
}


def indicators(df, ch_len, look, pct, exit_len, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(ch_len).max()
    donchian_low = low.rolling(ch_len).min()
    rng = donchian_high - donchian_low
    width = rng / close

    def _pct_rank(x):
        x = np.asarray(x, dtype=float)
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return float((valid < last).mean())

    width_rank = width.rolling(look, min_periods=look).apply(_pct_rank, raw=True)

    prior_high = donchian_high.shift(1)
    exit_low = low.rolling(exit_len).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["width"] = width
    out["width_rank"] = width_rank
    out["prior_high"] = prior_high
    out["exit_low"] = exit_low
    out["compression"] = (width_rank < pct).astype(float)
    return out


def generate_signals(df, ch_len, look, pct, exit_len, max_hold):
    ind = indicators(df, ch_len, look, pct, exit_len, max_hold)

    close = df["close"]

    compression_prev = ind["compression"].shift(1).fillna(0).astype(bool)
    breakout = close > ind["prior_high"]

    raw_entry = (compression_prev & breakout).fillna(False)

    exit_channel = (close < ind["exit_low"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.to_numpy()
    exit_channel_vals = exit_channel.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_channel_vals[i] or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits