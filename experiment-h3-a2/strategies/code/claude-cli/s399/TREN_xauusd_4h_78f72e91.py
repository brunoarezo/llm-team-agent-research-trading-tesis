import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (15, 60, "int"),
    "sma_long": (80, 220, "int"),
    "salida_n": (6, 25, "int"),
    "hold_max": (30, 100, "int"),
}


def indicators(df, canal_n, sma_long, salida_n, hold_max):
    close = df["close"]

    canal_max_prev = close.shift(1).rolling(canal_n).max()
    canal_min_prev_exit = close.shift(1).rolling(salida_n).min()

    sma_l = close.rolling(sma_long).mean()
    sma_l_lag = sma_l.shift(sma_long // 2)
    sma_slope = sma_l - sma_l_lag

    out = pd.DataFrame(index=df.index)
    out["canal_max_prev"] = canal_max_prev
    out["canal_min_prev_exit"] = canal_min_prev_exit
    out["sma_long"] = sma_l
    out["sma_long_lag"] = sma_l_lag
    out["sma_slope"] = sma_slope
    return out


def generate_signals(df, canal_n, sma_long, salida_n, hold_max):
    close = df["close"]
    ind = indicators(df, canal_n, sma_long, salida_n, hold_max)

    breakout_up = close > ind["canal_max_prev"]
    slope_positive = ind["sma_slope"] > 0

    raw_entry = (breakout_up & slope_positive).fillna(False)

    breakdown = (close < ind["canal_min_prev_exit"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    raw_entry_arr = raw_entry.to_numpy()
    breakdown_arr = breakdown.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            if breakdown_arr[i] or bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits