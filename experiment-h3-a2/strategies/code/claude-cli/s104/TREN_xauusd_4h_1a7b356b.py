import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 80, "int"),
    "exit_n": (5, 30, "int"),
    "trend_n": (20, 100, "int"),
    "slope_lag": (3, 20, "int"),
    "max_hold": (20, 120, "int"),
}


def indicators(df, entry_n, exit_n, trend_n, slope_lag, max_hold):
    close = df["close"]

    donchian_high_entry = close.shift(1).rolling(entry_n).max()
    donchian_low_exit = close.shift(1).rolling(exit_n).min()

    sma_trend = close.rolling(trend_n).mean()
    sma_trend_lagged = sma_trend.shift(slope_lag)
    slope = sma_trend - sma_trend_lagged

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_trend"] = sma_trend
    out["sma_trend_lagged"] = sma_trend_lagged
    out["slope"] = slope
    return out


def generate_signals(df, entry_n, exit_n, trend_n, slope_lag, max_hold):
    close = df["close"]
    ind = indicators(df, entry_n, exit_n, trend_n, slope_lag, max_hold)

    breakout_up = close > ind["donchian_high_entry"]
    slope_positive = ind["slope"] > 0

    entries = (breakout_up & slope_positive).fillna(False)

    breakdown = close < ind["donchian_low_exit"]
    exit_signal = breakdown.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_arr[i] or bars_held >= max_hold:
                final_exits[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(final_exits, index=df.index)

    return entries, exits