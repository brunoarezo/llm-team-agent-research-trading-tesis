import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_n": (10, 40, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (1.0, 3.0, "float"),
    "comp_n": (5, 25, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ema_n, atr_n, k_atr, comp_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()
    ema = close.ewm(span=ema_n, min_periods=ema_n, adjust=False).mean()
    upper_band = ema + k_atr * atr
    atr_ref = atr.shift(comp_n)
    contraction = atr < atr_ref
    breakout = close > upper_band

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["ema"] = ema
    out["upper_band"] = upper_band
    out["atr_ref"] = atr_ref
    out["contraction"] = contraction
    out["breakout"] = breakout
    return out


def generate_signals(df, ema_n, atr_n, k_atr, comp_n, hold_max):
    ind = indicators(df, ema_n, atr_n, k_atr, comp_n, hold_max)
    close = df["close"]

    contraction_prev = ind["contraction"].shift(1)
    breakout_prev = ind["breakout"].shift(1)

    entries = (contraction_prev & breakout_prev).fillna(False)

    exit_center = (close < ind["ema"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_center_arr = exit_center.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if exit_center_arr[i] or bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits