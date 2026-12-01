import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (30, 100, "int"),
    "vol_ma": (5, 30, "int"),
    "vol_ratio": (0.5, 1.2, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_fast, ma_slow, vol_ma, vol_ratio, hold_max):
    close = df["close"]
    volume = df["volume"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()
    vol_avg = volume.rolling(vol_ma).mean()

    fast_ma_prev = fast_ma.shift(1)
    slow_ma_prev = slow_ma.shift(1)
    vol_avg_prev = vol_avg.shift(1)

    uptrend = (fast_ma_prev > slow_ma_prev) & (close.shift(1) > slow_ma_prev)
    shallow_pullback = (close < fast_ma_prev) & (close > slow_ma_prev)
    low_activity = volume < (vol_avg_prev * vol_ratio)

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["vol_avg"] = vol_avg
    out["uptrend"] = uptrend
    out["shallow_pullback"] = shallow_pullback
    out["low_activity"] = low_activity
    return out


def generate_signals(df, ma_fast, ma_slow, vol_ma, vol_ratio, hold_max):
    close = df["close"]
    ind = indicators(df, ma_fast, ma_slow, vol_ma, vol_ratio, hold_max)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]

    entries = ind["uptrend"] & ind["shallow_pullback"] & ind["low_activity"]
    entries = entries.fillna(False)

    back_above_fast = close > fast_ma
    invalidation = close < slow_ma
    exit_condition = (back_above_fast | invalidation).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entries_arr = entries.to_numpy()
    exit_arr = exit_condition.to_numpy()

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    return entries, exits