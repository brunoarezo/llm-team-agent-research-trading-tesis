import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 180, "int"),
    "k_entry": (1.0, 3.0, "float"),
    "n_down": (5, 20, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, lookback, k_entry, n_down, hold_max):
    close = df["close"]

    ma = close.rolling(lookback).mean()
    sd = close.rolling(lookback).std()

    lower_band = ma - k_entry * sd

    ret_n = close / close.shift(n_down) - 1.0

    dist_to_ma = close - ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["ret_n"] = ret_n
    out["dist_to_ma"] = dist_to_ma
    return out


def generate_signals(df, lookback, k_entry, n_down, hold_max):
    close = df["close"]
    ind = indicators(df, lookback, k_entry, n_down, hold_max)

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    ret_n = ind["ret_n"]

    raw_entry_cond = (close < lower_band) & (ret_n < 0.0) & ma.notna() & ret_n.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    close_vals = close.values
    ma_vals = ma.values
    cond_vals = raw_entry_cond.values

    for i in range(len(df)):
        if not in_position:
            if cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_signal = False
            if not np.isnan(ma_vals[i]) and close_vals[i] > ma_vals[i]:
                exit_signal = True
            elif bars_in_position >= hold_max:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits