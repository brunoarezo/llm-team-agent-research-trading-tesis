import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (1, 7, "int"),
    "exit_hour": (8, 15, "int"),
    "lookback": (2, 12, "int"),
    "max_hold": (4, 16, "int"),
}


def indicators(df, entry_hour, exit_hour, lookback, max_hold):
    hours = df.index.hour
    # retorno acumulado de las ultimas `lookback` barras ya cerradas (sin incluir la actual)
    log_ret = np.log(df["close"] / df["close"].shift(1))
    cum_ret_closed = log_ret.rolling(window=lookback).sum().shift(1)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hours
    out["log_ret"] = log_ret
    out["cum_ret_closed"] = cum_ret_closed
    out["is_entry_hour"] = (hours == entry_hour).astype(int)
    out["is_exit_hour"] = (hours == exit_hour).astype(int)
    return out


def generate_signals(df, entry_hour, exit_hour, lookback, max_hold):
    ind = indicators(df, entry_hour, exit_hour, lookback, max_hold)

    entries = (ind["is_entry_hour"] == 1) & (ind["cum_ret_closed"] < 0)
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_hour_arr = ind["is_exit_hour"].to_numpy()
    n = len(df)

    for pos in entry_positions:
        limit = min(pos + max_hold, n - 1)
        exit_pos = None
        for j in range(pos + 1, limit + 1):
            if exit_hour_arr[j] == 1:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits