import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_window": (10, 45, "int"),
    "entry_t": (0.05, 0.25, "float"),
    "exit_t": (-0.10, 0.10, "float"),
    "ma_filter": (15, 70, "int"),
}


def indicators(df, ret_window, entry_t, exit_t, ma_filter):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    mean_ret = log_ret.rolling(window=ret_window, min_periods=ret_window).mean()
    std_ret = log_ret.rolling(window=ret_window, min_periods=ret_window).std()

    drift = mean_ret / std_ret.replace(0.0, np.nan)

    ma = close.rolling(window=ma_filter, min_periods=ma_filter).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["mean_ret"] = mean_ret
    out["std_ret"] = std_ret
    out["drift"] = drift
    out["ma_filter"] = ma
    out["close_above_ma"] = close > ma

    return out


def generate_signals(df, ret_window, entry_t, exit_t, ma_filter):
    ind = indicators(df, ret_window, entry_t, exit_t, ma_filter)

    drift = ind["drift"]
    drift_prev = drift.shift(1)

    close = df["close"]
    ma = ind["ma_filter"]

    cross_up = (drift_prev <= entry_t) & (drift > entry_t)
    above_ma = close > ma

    entries = cross_up & above_ma
    entries = entries.fillna(False)

    drift_exit = drift < exit_t
    below_ma = close < ma

    exits = drift_exit | below_ma
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits