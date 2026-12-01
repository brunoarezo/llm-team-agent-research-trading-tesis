import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_fast": (5, 30, "int"),
    "sma_slow": (40, 120, "int"),
    "slope_n": (5, 30, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, sma_fast, sma_slow, slope_n, hold_max):
    close = df["close"]
    low = df["low"]

    fast_ma = close.rolling(sma_fast).mean()
    slow_ma = close.rolling(sma_slow).mean()
    slow_ma_ref = slow_ma.shift(slope_n)
    slope = slow_ma - slow_ma_ref

    touch_fast = low <= fast_ma

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_ma_slope"] = slope
    out["touch_fast"] = touch_fast.astype(float)
    out["close_above_slow"] = (close > slow_ma).astype(float)
    out["close_above_fast"] = (close > fast_ma).astype(float)
    return out


def generate_signals(df, sma_fast, sma_slow, slope_n, hold_max):
    close = df["close"]
    low = df["low"]

    fast_ma = close.rolling(sma_fast).mean()
    slow_ma = close.rolling(sma_slow).mean()
    slope_positive = slow_ma > slow_ma.shift(slope_n)

    uptrend = slope_positive & (close > slow_ma)

    touched_fast_recently = (low <= fast_ma).rolling(sma_fast).max().astype(bool)

    recovered = (close > fast_ma) & (close.shift(1) <= fast_ma.shift(1))

    entries = uptrend & touched_fast_recently & recovered
    entries = entries.fillna(False)

    exit_trend = (close < slow_ma).fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_trend_arr = exit_trend.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_trend_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits