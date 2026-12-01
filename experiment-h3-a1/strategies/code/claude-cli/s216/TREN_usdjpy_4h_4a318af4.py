import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "slow_ma": (20, 80, "int"),
    "slope_lookback": (5, 30, "int"),
    "exit_n": (5, 40, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, donchian_n, slow_ma, slope_lookback, exit_n, hold_max):
    close = df["close"]

    donchian_high_prev = close.shift(1).rolling(donchian_n).max()
    donchian_low_exit_prev = close.shift(1).rolling(exit_n).min()

    ma = close.rolling(slow_ma).mean()
    ma_prev = ma.shift(slope_lookback)
    ma_slope = ma - ma_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_exit_prev"] = donchian_low_exit_prev
    out["ma"] = ma
    out["ma_prev"] = ma_prev
    out["ma_slope"] = ma_slope

    return out


def generate_signals(df, donchian_n, slow_ma, slope_lookback, exit_n, hold_max):
    ind = indicators(df, donchian_n, slow_ma, slope_lookback, exit_n, hold_max)
    close = df["close"]

    breakout = close > ind["donchian_high_prev"]
    slope_ok = ind["ma_slope"] > 0
    entries = (breakout & slope_ok).fillna(False)

    channel_exit = (close < ind["donchian_low_exit_prev"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    channel_exit_arr = channel_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if channel_exit_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits