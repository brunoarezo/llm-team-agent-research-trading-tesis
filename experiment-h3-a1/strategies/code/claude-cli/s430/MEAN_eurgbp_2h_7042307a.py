import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (10, 150, "int"),
    "dev_atr": (0.5, 3.0, "float"),
    "atr_len": (10, 60, "int"),
    "max_hold": (4, 30, "int"),
}


def indicators(df, ma_len, dev_atr, atr_len, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    anchor = close.rolling(window=ma_len, min_periods=ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    deviation = anchor - close
    threshold = dev_atr * atr

    out = pd.DataFrame(index=df.index)
    out["anchor"] = anchor
    out["atr"] = atr
    out["deviation"] = deviation
    out["threshold"] = threshold
    out["below_by"] = deviation - threshold
    return out


def generate_signals(df, ma_len, dev_atr, atr_len, max_hold):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_len, dev_atr, atr_len, max_hold)
    anchor = ind["anchor"]
    atr = ind["atr"]

    valid = anchor.notna() & atr.notna()

    stretched = valid & (close < (anchor - dev_atr * atr))
    exhausted = close > low

    raw_entry = stretched & exhausted

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    entry_idx = -1

    close_vals = close.values
    anchor_vals = anchor.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_position += 1
            reverted = (not np.isnan(anchor_vals[i])) and close_vals[i] > anchor_vals[i]
            timed_out = bars_in_position >= max_hold
            if reverted or timed_out:
                exits.iat[i] = True
                in_position = False
                bars_in_position = 0
                entry_idx = -1
        else:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_position = 0
                entry_idx = i

    return entries, exits