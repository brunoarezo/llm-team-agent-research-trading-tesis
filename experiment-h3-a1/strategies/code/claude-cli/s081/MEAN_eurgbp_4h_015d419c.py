import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (100, 300, "int"),
    "entry_k": (1.5, 3.5, "float"),
    "exit_k": (0.0, 1.5, "float"),
    "hold_max": (50, 400, "int"),
}


def indicators(df, ma_n, entry_k, exit_k, hold_max):
    close = df["close"]
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    sd = close.rolling(window=ma_n, min_periods=ma_n).std()

    lower_entry = ma - entry_k * sd
    lower_exit = ma - exit_k * sd
    dist_z = (close - ma) / sd

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_entry"] = lower_entry
    out["lower_exit"] = lower_exit
    out["dist_z"] = dist_z
    return out


def generate_signals(df, ma_n, entry_k, exit_k, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, entry_k, exit_k, hold_max)

    raw_entry = close < ind["lower_entry"]
    raw_exit_level = close >= ind["lower_exit"]

    valid = ind["ma"].notna() & ind["sd"].notna()
    raw_entry = raw_entry & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    idx = df.index
    for i in range(len(idx)):
        ts = idx[i]

        if not in_position:
            if raw_entry.loc[ts]:
                entries.loc[ts] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_now = bool(raw_exit_level.loc[ts]) or (bars_in_trade >= hold_max)
            if exit_now:
                exits.loc[ts] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits