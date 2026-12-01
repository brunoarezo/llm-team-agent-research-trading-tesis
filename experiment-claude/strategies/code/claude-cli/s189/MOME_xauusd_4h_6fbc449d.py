import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (10, 40, "int"),
    "q_min": (0.10, 0.60, "float"),
    "exit_ma": (5, 25, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, lookback, q_min, exit_ma, hold_max):
    close = df["close"]

    ret_n = close / close.shift(lookback) - 1.0

    log_ret = np.log(close / close.shift(1))
    vol_n = log_ret.rolling(lookback).std()

    calidad = ret_n / (vol_n * np.sqrt(lookback))

    prev_max = close.shift(1).rolling(lookback - 1).max()

    exit_ma_line = close.rolling(exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["vol_n"] = vol_n
    out["calidad"] = calidad
    out["prev_max"] = prev_max
    out["exit_ma"] = exit_ma_line
    return out


def generate_signals(df, lookback, q_min, exit_ma, hold_max):
    close = df["close"]
    ind = indicators(df, lookback, q_min, exit_ma, hold_max)

    ret_n = ind["ret_n"]
    calidad = ind["calidad"]
    prev_max = ind["prev_max"]
    exit_ma_line = ind["exit_ma"]

    raw_entry = (ret_n > 0) & (calidad > q_min) & (close > prev_max)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    ret_n_vals = ret_n.values
    close_vals = close.values
    exit_ma_vals = exit_ma_line.values
    raw_entry_vals = raw_entry.values

    n = len(df)
    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            ret_ok = not np.isnan(ret_n_vals[i]) and ret_n_vals[i] <= 0
            ma_ok = not np.isnan(exit_ma_vals[i]) and close_vals[i] < exit_ma_vals[i]
            time_ok = bars_in_trade >= hold_max
            if ret_ok or ma_ok or time_ok:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits