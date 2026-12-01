import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "k": (1.2, 3.0, "float"),
    "mom_len": (3, 30, "int"),
    "ma_len": (5, 50, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_len, k, mom_len, ma_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    avg_rng = rng.rolling(atr_len).mean().shift(1)

    rng_ratio = rng / avg_rng

    close_pos = (close - low) / rng.replace(0, np.nan)

    close_mom = close - close.shift(mom_len)

    ma_close = close.rolling(ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range"] = avg_rng
    out["range_ratio"] = rng_ratio
    out["close_pos"] = close_pos
    out["close_mom"] = close_mom
    out["ma_close"] = ma_close
    return out


def generate_signals(df, atr_len, k, mom_len, ma_len, hold_max):
    ind = indicators(df, atr_len, k, mom_len, ma_len, hold_max)

    extreme_range = ind["range_ratio"] > k
    absorbed_close = ind["close_pos"] > 0.6
    pullback = ind["close_mom"] < 0

    trigger_valid = extreme_range.fillna(False) & absorbed_close.fillna(False) & pullback.fillna(False)

    entries = trigger_valid.shift(1).fillna(False).astype(bool)

    close = df["close"]
    ma_close = ind["ma_close"]
    above_ma = (close > ma_close).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    above_ma_arr = above_ma.to_numpy()

    in_pos = False
    exit_bar = -1
    for i in range(n):
        if in_pos:
            bars_held = i - entry_bar
            if above_ma_arr[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_pos = False
        if not in_pos and entries.iloc[i]:
            in_pos = True
            entry_bar = i

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits