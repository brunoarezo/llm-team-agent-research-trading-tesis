import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (5, 40, "int"),
    "factor_calma": (0.3, 1.3, "float"),
    "n_salida": (5, 40, "int"),
    "max_hold": (10, 150, "int"),
}


def indicators(df, n_canal, factor_calma, n_salida, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rolling_high = high.shift(1).rolling(window=n_canal, min_periods=n_canal).max()
    rolling_low = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    returns = close.pct_change()
    vol_short = returns.rolling(window=24, min_periods=24).std()
    vol_long = returns.rolling(window=200, min_periods=200).std()
    vol_threshold = vol_long * factor_calma

    out = pd.DataFrame(index=df.index)
    out["rolling_high"] = rolling_high
    out["rolling_low"] = rolling_low
    out["vol_short"] = vol_short
    out["vol_long"] = vol_long
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df, n_canal, factor_calma, n_salida, max_hold):
    ind = indicators(df, n_canal, factor_calma, n_salida, max_hold)
    close = df["close"]

    raw_entry = (close > ind["rolling_high"]) & (ind["vol_short"] < ind["vol_threshold"])
    raw_exit = close < ind["rolling_low"]

    raw_entry_arr = raw_entry.fillna(False).to_numpy(dtype=bool).copy()
    raw_exit_arr = raw_exit.fillna(False).to_numpy(dtype=bool).copy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if raw_exit_arr[i] or bars_in_pos >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits