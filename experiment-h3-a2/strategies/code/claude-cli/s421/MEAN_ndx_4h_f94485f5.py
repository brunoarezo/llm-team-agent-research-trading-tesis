import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (15, 70, "int"),
    "atr_len": (10, 35, "int"),
    "d_entry": (0.75, 3.0, "float"),
    "low_len": (4, 20, "int"),
    "max_hold": (4, 25, "int"),
}


def indicators(df, ma_len, atr_len, d_entry, low_len, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(ma_len).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    d = (ma - close) / atr

    rolling_low = close.rolling(low_len).min()
    is_lowest = close <= rolling_low

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["d"] = d
    out["rolling_low"] = rolling_low
    out["is_lowest"] = is_lowest.astype(float)
    return out


def generate_signals(df, ma_len, atr_len, d_entry, low_len, max_hold):
    ind = indicators(df, ma_len, atr_len, d_entry, low_len, max_hold)
    close = df["close"]
    ma = ind["ma"]
    d = ind["d"]
    is_lowest = ind["is_lowest"] > 0

    valid = ma.notna() & d.notna()

    entries = valid & (d > d_entry) & is_lowest
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            cond_revert = close.iloc[i] > ma.iloc[i] if not pd.isna(ma.iloc[i]) else False
            cond_time = bars_held >= max_hold
            if cond_revert or cond_time:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries.iloc[i]:
                in_position = True
                bars_held = 0

    return entries, exits