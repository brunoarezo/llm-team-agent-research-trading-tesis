import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (20, 100, "int"),
    "slope_n": (3, 20, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_fast, ma_slow, slope_n, hold_max):
    close = df["close"]

    fast = close.rolling(ma_fast).mean()
    slow = close.rolling(ma_slow).mean()
    slope_slow = slow - slow.shift(slope_n)

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = fast
    out["ma_slow"] = slow
    out["slope_slow"] = slope_slow
    return out


def generate_signals(df, ma_fast, ma_slow, slope_n, hold_max):
    close = df["close"]

    fast = close.rolling(ma_fast).mean()
    slow = close.rolling(ma_slow).mean()
    slope_slow = slow - slow.shift(slope_n)

    close_prev = close.shift(1)
    fast_prev = fast.shift(1)

    cross_up_fast = (close_prev <= fast_prev) & (close > fast)
    fast_above_slow = fast > slow
    slope_positive = slope_slow > 0

    entries = cross_up_fast & fast_above_slow & slope_positive
    entries = entries.fillna(False)

    lose_fast = close < fast
    fast_below_slow = fast < slow

    exits_signal = (lose_fast | fast_below_slow).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exits_signal_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits