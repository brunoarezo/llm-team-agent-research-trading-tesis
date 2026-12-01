import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 40, "int"),
    "slow_ma": (30, 120, "int"),
    "slope_lookback": (5, 30, "int"),
    "exit_n": (5, 25, "int"),
    "max_hold": (20, 150, "int"),
}


def indicators(df, donchian_n, slow_ma, slope_lookback, exit_n, max_hold):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low_exit = close.shift(1).rolling(exit_n).min()

    sma_slow = close.rolling(slow_ma).mean()
    sma_slow_lagged = sma_slow.shift(slope_lookback)
    slope = sma_slow - sma_slow_lagged

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_slow"] = sma_slow
    out["sma_slow_lagged"] = sma_slow_lagged
    out["slope"] = slope
    return out


def generate_signals(df, donchian_n, slow_ma, slope_lookback, exit_n, max_hold):
    close = df["close"]
    ind = indicators(df, donchian_n, slow_ma, slope_lookback, exit_n, max_hold)

    breakout = close > ind["donchian_high"]
    positive_slope = ind["slope"] > 0

    entries = (breakout & positive_slope).fillna(False)

    exit_breakdown = (close < ind["donchian_low_exit"]).fillna(False)

    entries_vals = entries.to_numpy()
    exit_breakdown_vals = exit_breakdown.to_numpy()
    n = len(df)
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_breakdown_vals[i] or bars_in_position >= max_hold:
                exits_vals[i] = True
                in_position = False
                bars_in_position = 0
        if not in_position and entries_vals[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits