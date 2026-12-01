import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_lookback": (15, 200, "int"),
    "exit_lookback": (5, 50, "int"),
}


def indicators(df, mom_lookback, exit_lookback):
    close = df["close"]

    momentum = close - close.shift(mom_lookback)

    rolling_min_close = close.shift(1).rolling(exit_lookback).min()
    rolling_max_close = close.shift(1).rolling(exit_lookback).max()

    idx = df.index
    is_weekday = idx.dayofweek < 5
    is_friday = idx.dayofweek == 4
    hour = idx.hour
    friday_close_window = is_friday & (hour >= 20)

    out = pd.DataFrame(index=idx)
    out["momentum"] = momentum
    out["rolling_min_close"] = rolling_min_close
    out["rolling_max_close"] = rolling_max_close
    out["is_weekday"] = is_weekday.astype(int)
    out["friday_close_window"] = friday_close_window.astype(int)
    return out


def generate_signals(df, mom_lookback, exit_lookback):
    close = df["close"]
    ind = indicators(df, mom_lookback, exit_lookback)

    momentum = ind["momentum"]
    rolling_min_close = ind["rolling_min_close"]
    is_weekday = ind["is_weekday"].astype(bool)
    friday_close_window = ind["friday_close_window"].astype(bool)

    momentum_up = momentum > 0
    momentum_down = momentum < 0
    below_rolling_min = close < rolling_min_close

    entries = is_weekday & momentum_up
    entries = entries.fillna(False)

    exits = friday_close_window | momentum_down | below_rolling_min
    exits = exits.fillna(False)

    entries = entries & ~exits

    return entries, exits