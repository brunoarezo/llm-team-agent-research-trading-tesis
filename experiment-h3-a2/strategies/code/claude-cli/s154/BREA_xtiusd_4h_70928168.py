import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (40, 60, "int"),
    "exit_n": (5, 25, "int"),
    "atr_len": (7, 21, "int"),
    "atr_mult": (0.9, 1.6, "float"),
    "hold_max": (20, 80, "int"),
}


def indicators(df, donchian_n, exit_n, atr_len, atr_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    entry_high = high.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()
    exit_low = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_len, adjust=False, min_periods=atr_len).mean()
    atr_avg = atr.rolling(window=100, min_periods=100).mean()

    out = pd.DataFrame(index=df.index)
    out["entry_high"] = entry_high
    out["exit_low"] = exit_low
    out["atr"] = atr
    out["atr_avg"] = atr_avg
    out["atr_ratio"] = atr / atr_avg
    return out


def generate_signals(df, donchian_n, exit_n, atr_len, atr_mult, hold_max):
    ind = indicators(df, donchian_n, exit_n, atr_len, atr_mult, hold_max)

    close = df["close"]

    breakout = close > ind["entry_high"]
    range_expansion = ind["atr_ratio"] >= atr_mult

    entries = (breakout & range_expansion).fillna(False)

    donchian_exit = (close < ind["exit_low"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    donchian_exit_arr = donchian_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if donchian_exit_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits