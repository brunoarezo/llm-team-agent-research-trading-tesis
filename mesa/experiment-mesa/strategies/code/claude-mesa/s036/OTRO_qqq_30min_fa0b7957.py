import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "thr_day": (0.5, 1.6, "float"),
    "hold_max": (2, 5, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, thr_day, hold_max):
    close = df["close"]
    tr = _true_range(df)
    # atr usa solo barras ya cerradas anteriores a la actual
    atr = tr.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()
    atr_rel = atr / close

    c_ref = close.shift(6)
    r_bloque = np.log(close / c_ref) / atr_rel

    hour = df.index.hour
    minute = df.index.minute
    entry_window = pd.Series(
        ((hour == 20) & (minute == 30)) |
        ((hour == 21) & (minute == 0)) |
        ((hour == 21) & (minute == 30)),
        index=df.index,
    )
    is_bell = pd.Series((hour == 23) & (minute == 0), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr_rel"] = atr_rel
    out["r_bloque"] = r_bloque
    out["entry_window"] = entry_window
    out["is_bell"] = is_bell
    return out


def generate_signals(df, atr_n, thr_day, hold_max):
    ind = indicators(df, atr_n, thr_day, hold_max)
    r_bloque = ind["r_bloque"]
    entry_window = ind["entry_window"]
    is_bell = ind["is_bell"]

    n = len(df)
    raw_entry_cond = entry_window & (r_bloque >= thr_day) & r_bloque.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    raw_vals = raw_entry_cond.values
    bell_vals = is_bell.values

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if bars_since_entry >= hold_max or bell_vals[i]:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0

    return entries, exits