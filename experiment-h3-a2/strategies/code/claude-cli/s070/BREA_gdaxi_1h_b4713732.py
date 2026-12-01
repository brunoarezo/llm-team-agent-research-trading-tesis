import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_entry": (10, 60, "int"),
    "n_exit": (5, 40, "int"),
    "n_trend": (20, 120, "int"),
    "atr_mult_med": (0.7, 1.5, "float"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, n_entry, n_exit, n_trend, atr_mult_med, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_upper = high.rolling(n_entry).max().shift(1)
    donchian_lower = low.rolling(n_exit).min().shift(1)
    sma_trend = close.rolling(n_trend).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr14 = tr.rolling(14).mean()
    atr_median100 = atr14.rolling(100).median()

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["donchian_lower"] = donchian_lower
    out["sma_trend"] = sma_trend
    out["atr14"] = atr14
    out["atr_median100"] = atr_median100
    out["atr_threshold"] = atr_median100 * atr_mult_med
    return out


def generate_signals(df, n_entry, n_exit, n_trend, atr_mult_med, max_hold):
    ind = indicators(df, n_entry, n_exit, n_trend, atr_mult_med, max_hold)
    close = df["close"]

    prev_close = close.shift(1)

    cross_up = (close > ind["donchian_upper"]) & (prev_close <= ind["donchian_upper"])
    trend_ok = close > ind["sma_trend"]
    vol_ok = ind["atr14"] > ind["atr_threshold"]

    entries = cross_up & trend_ok & vol_ok
    entries = entries.fillna(False)

    cross_down = (close < ind["donchian_lower"]) & (prev_close >= ind["donchian_lower"])
    channel_exit = cross_down.fillna(False)

    n = len(df)
    exits = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy()
    channel_exit_arr = channel_exit.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if channel_exit_arr[i] or bars_in_trade >= max_hold:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits