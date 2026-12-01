import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "trend_n": (30, 150, "int"),
    "exit_n": (5, 30, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    exit_low = close.shift(1).rolling(exit_n).min()
    trend_ma = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["trend_ma"] = trend_ma
    out["close"] = close
    return out


def generate_signals(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    exit_low = close.shift(1).rolling(exit_n).min()
    trend_ma = close.rolling(trend_n).mean()

    entries = (close > donchian_high) & (close > trend_ma)
    entries = entries.fillna(False)

    structural_exit = (close < exit_low).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    structural_exit_arr = structural_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if structural_exit_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits