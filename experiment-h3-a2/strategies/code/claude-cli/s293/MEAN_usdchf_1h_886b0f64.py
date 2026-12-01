import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "n_ma": (10, 60, "int"),
    "k_entry": (1.0, 2.5, "float"),
    "k_exit": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_vol, n_ma, k_entry, k_exit, hold_max):
    close = df["close"]

    log_close = np.log(close)
    r = log_close - log_close.shift(1)

    sigma = r.rolling(n_vol).std()

    ma = close.rolling(n_ma).mean()
    log_ma = np.log(ma)

    denom = sigma * math.sqrt(n_ma)
    z = (log_close - log_ma) / denom.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma
    out["ma"] = ma
    out["z"] = z
    return out


def generate_signals(df, n_vol, n_ma, k_entry, k_exit, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_vol, n_ma, k_entry, k_exit, hold_max)
    z = ind["z"]

    prev_low = low.shift(1)

    raw_entry = (z < -k_entry) & (close > prev_low)
    raw_entry = raw_entry.fillna(False)

    exit_condition = (z >= -k_exit).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    z_vals = z.values
    exit_vals = exit_condition.values
    entry_vals = raw_entry.values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i] and not np.isnan(z_vals[i]):
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_vals[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits