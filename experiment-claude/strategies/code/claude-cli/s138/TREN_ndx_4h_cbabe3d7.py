import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "slow_ma": (30, 150, "int"),
    "slope_lb": (5, 40, "int"),
    "exit_n": (5, 40, "int"),
    "max_hold": (10, 120, "int"),
}


def indicators(df, donchian_n, slow_ma, slope_lb, exit_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high_prev = high.shift(1).rolling(donchian_n).max()
    donchian_low_prev = low.shift(1).rolling(exit_n).min()

    ma_slow = close.rolling(slow_ma).mean()
    ma_slow_lag = ma_slow.shift(slope_lb)
    ma_slope = ma_slow - ma_slow_lag

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_prev"] = donchian_low_prev
    out["ma_slow"] = ma_slow
    out["ma_slope"] = ma_slope
    return out


def generate_signals(df, donchian_n, slow_ma, slope_lb, exit_n, max_hold):
    close = df["close"]
    ind = indicators(df, donchian_n, slow_ma, slope_lb, exit_n, max_hold)

    breakout_up = close > ind["donchian_high_prev"]
    slope_positive = ind["ma_slope"] > 0

    entries_raw = (breakout_up & slope_positive).fillna(False)

    breakdown = (close < ind["donchian_low_prev"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries_raw.to_numpy()
    breakdown_arr = breakdown.to_numpy()
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if breakdown_arr[i] or bars_in_pos >= max_hold:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits