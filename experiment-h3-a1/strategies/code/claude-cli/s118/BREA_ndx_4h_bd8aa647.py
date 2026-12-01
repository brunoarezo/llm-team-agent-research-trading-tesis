import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (20, 100, "int"),
    "exit_n": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)
    trend_ma = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["trend_ma"] = trend_ma
    out["close"] = close
    return out


def generate_signals(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)
    trend_ma = close.rolling(trend_n).mean()

    entries = (close > donchian_high) & (close > trend_ma)
    entries = entries.fillna(False)

    exit_channel = close < donchian_low_exit
    exit_trend = close < trend_ma
    exits_signal = (exit_channel | exit_trend).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()
    exits_final = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exits_signal_arr[i] or bars_in_pos >= hold_max:
                exits_final[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_final, index=df.index)

    return entries, exits