import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 40, "int"),
    "exit_lookback": (3, 20, "int"),
    "max_hold": (4, 30, "int"),
}


def indicators(df, lookback, exit_lookback, max_hold):
    close = df["close"]

    # Máximo de los `lookback` cierres ANTERIORES a la barra actual
    # (shift(1) excluye la barra actual, evitando look-ahead).
    rolling_max_close = close.shift(1).rolling(window=lookback, min_periods=lookback).max()

    # Mínimo de los `exit_lookback` cierres ANTERIORES a la barra actual.
    rolling_min_close = close.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).min()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["rolling_max_close"] = rolling_max_close
    out["rolling_min_close"] = rolling_min_close
    out["dist_to_breakout"] = close - rolling_max_close
    out["dist_to_exit_floor"] = close - rolling_min_close
    return out


def generate_signals(df, lookback, exit_lookback, max_hold):
    close = df["close"]
    n = len(df)

    ind = indicators(df, lookback, exit_lookback, max_hold)
    rolling_max_close = ind["rolling_max_close"]
    rolling_min_close = ind["rolling_min_close"]

    # Señal cruda de entrada: el cierre actual supera el máximo de los
    # `lookback` cierres previos.
    raw_entry = close > rolling_max_close

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    rolling_min_vals = rolling_min_close.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            min_floor = rolling_min_vals[i]
            exit_by_channel = (not np.isnan(min_floor)) and (close_vals[i] < min_floor)
            exit_by_time = bars_in_trade >= max_hold

            if exit_by_channel or exit_by_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits