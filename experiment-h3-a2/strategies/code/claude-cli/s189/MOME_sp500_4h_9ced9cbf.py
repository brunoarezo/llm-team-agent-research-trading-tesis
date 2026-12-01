import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 20, "int"),
    "k_up": (5, 15, "int"),
    "vol_ratio": (0.5, 1.2, "float"),
    "m": (30, 120, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n, k_up, vol_ratio, m, hold_max):
    close = df["close"]
    volume = df["volume"]

    up_close = (close > close.shift(1)).astype(float)
    up_count = up_close.rolling(n).sum()

    close_n_ago = close.shift(n)

    vol_ma_short = volume.rolling(n).mean()
    vol_ma_long = volume.rolling(m).mean()
    vol_ratio_actual = vol_ma_short / vol_ma_long

    close_ma_n = close.rolling(n).mean()

    out = pd.DataFrame(index=df.index)
    out["up_count"] = up_count
    out["close_n_ago"] = close_n_ago
    out["vol_ma_short"] = vol_ma_short
    out["vol_ma_long"] = vol_ma_long
    out["vol_ratio_actual"] = vol_ratio_actual
    out["close_ma_n"] = close_ma_n
    return out


def generate_signals(df, n, k_up, vol_ratio, m, hold_max):
    close = df["close"]
    ind = indicators(df, n, k_up, vol_ratio, m, hold_max)

    k_exit = max(k_up - 2, 1)

    cond_persistence = ind["up_count"] >= k_up
    cond_momentum = close > ind["close_n_ago"]
    cond_low_activity = ind["vol_ratio_actual"] < vol_ratio

    raw_entry = cond_persistence & cond_momentum & cond_low_activity
    raw_entry = raw_entry.fillna(False)

    cond_below_ma = close < ind["close_ma_n"]
    cond_persistence_fail = ind["up_count"] < k_exit
    raw_exit_signal = (cond_below_ma | cond_persistence_fail).fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = raw_entry.values
    exit_vals = raw_exit_signal.values

    for i in range(n_bars):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_vals[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits