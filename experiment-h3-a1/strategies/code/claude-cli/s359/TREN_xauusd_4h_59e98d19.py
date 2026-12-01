import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (10, 60, "int"),
    "ma_slow": (80, 220, "int"),
    "slope_lookback": (5, 40, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, ma_fast, ma_slow, slope_lookback, hold_max):
    close = df["close"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()
    slow_ma_prev = slow_ma.shift(slope_lookback)
    slope = slow_ma - slow_ma_prev

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_ma_prev"] = slow_ma_prev
    out["slope"] = slope
    out["close"] = close
    return out


def generate_signals(df, ma_fast, ma_slow, slope_lookback, hold_max):
    close = df["close"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()
    slow_ma_prev = slow_ma.shift(slope_lookback)

    fast_ma_prev = fast_ma.shift(1)
    close_prev = close.shift(1)

    cross_up = (close_prev <= fast_ma_prev) & (close > fast_ma)
    trend_up = fast_ma > slow_ma
    slope_positive = slow_ma > slow_ma_prev

    entries = cross_up & trend_up & slope_positive
    entries = entries.fillna(False)

    exit_signal = close < fast_ma
    exit_signal = exit_signal.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    exit_signal_arr = exit_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_signal_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits