import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_period": (10, 40, "int"),
    "exit_period": (5, 20, "int"),
    "slope_period": (100, 300, "int"),
    "slope_lookback": (10, 40, "int"),
    "max_bars_held": (20, 80, "int"),
}


def indicators(df, breakout_period, exit_period, slope_period, slope_lookback, max_bars_held):
    close = df["close"]

    prev_close = close.shift(1)
    rolling_high = prev_close.rolling(breakout_period).max()
    rolling_low = prev_close.rolling(exit_period).min()

    sma_long = close.rolling(slope_period).mean()
    sma_long_lagged = sma_long.shift(slope_lookback)
    slope = sma_long - sma_long_lagged

    out = pd.DataFrame(index=df.index)
    out["rolling_high"] = rolling_high
    out["rolling_low"] = rolling_low
    out["sma_long"] = sma_long
    out["sma_long_lagged"] = sma_long_lagged
    out["slope"] = slope
    return out


def generate_signals(df, breakout_period, exit_period, slope_period, slope_lookback, max_bars_held):
    close = df["close"]
    ind = indicators(df, breakout_period, exit_period, slope_period, slope_lookback, max_bars_held)

    regime_ok = ind["slope"] > 0
    breakout = close > ind["rolling_high"]

    entries = (breakout & regime_ok).fillna(False)

    breakdown = (close < ind["rolling_low"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.to_numpy()
    breakdown_arr = breakdown.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if breakdown_arr[i] or bars_in_trade >= max_bars_held:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits