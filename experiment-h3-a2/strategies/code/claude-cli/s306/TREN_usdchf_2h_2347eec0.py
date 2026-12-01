import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 40, "int"),
    "exit_n": (5, 25, "int"),
    "trend_n": (80, 250, "int"),
    "max_hold": (20, 120, "int"),
}


def indicators(df, don_n, exit_n, trend_n, max_hold):
    close = df["close"]

    donchian_high = close.shift(1).rolling(don_n).max()
    donchian_low_exit = close.shift(1).rolling(exit_n).min()
    trend_ma = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["trend_ma"] = trend_ma
    out["close"] = close
    out["above_trend"] = close > trend_ma
    return out


def generate_signals(df, don_n, exit_n, trend_n, max_hold):
    close = df["close"]

    donchian_high = close.shift(1).rolling(don_n).max()
    donchian_low_exit = close.shift(1).rolling(exit_n).min()
    trend_ma = close.rolling(trend_n).mean()

    entries = (close > donchian_high) & (close > trend_ma)
    entries = entries.fillna(False)

    exit_break = (close < donchian_low_exit) | (close < trend_ma)
    exit_break = exit_break.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_break.to_numpy()
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_arr[i] or bars_held >= max_hold:
                exits_out[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_out, index=df.index)

    return entries, exits