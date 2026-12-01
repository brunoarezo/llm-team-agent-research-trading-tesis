import pandas as pd
import numpy as np

PARAM_SPACE = {
    "clv_window": (10, 45, "int"),
    "clv_thresh": (0.54, 0.66, "float"),
    "exit_clv": (0.44, 0.52, "float"),
    "max_hold": (18, 60, "int"),
}


def _clv(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    rng = high - low
    clv = (close - low) / rng
    clv = clv.where(rng > 0, 0.5)
    return clv.clip(0.0, 1.0)


def indicators(df, clv_window, clv_thresh, exit_clv, max_hold):
    clv = _clv(df)
    clv_ma = clv.rolling(window=clv_window, min_periods=clv_window).mean()
    close_ma = df["close"].rolling(window=clv_window, min_periods=clv_window).mean()

    out = pd.DataFrame(index=df.index)
    out["clv"] = clv
    out["clv_ma"] = clv_ma
    out["close_ma"] = close_ma
    out["above_close_ma"] = df["close"] > close_ma
    return out


def generate_signals(df, clv_window, clv_thresh, exit_clv, max_hold):
    ind = indicators(df, clv_window, clv_thresh, exit_clv, max_hold)
    clv_ma = ind["clv_ma"]
    above = ind["above_close_ma"]

    entry_cond = (clv_ma >= clv_thresh) & above
    exit_signal_cond = clv_ma < exit_clv

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_cond.to_numpy()
    exit_vals = exit_signal_cond.to_numpy()
    valid = clv_ma.notna().to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_vals[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if valid[i] and entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits