import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "atr_n": (7, 28, "int"),
    "atr_ma_mult": (2, 8, "int"),
    "max_hold": (10, 120, "int"),
}


def indicators(df, don_n, exit_n, atr_n, atr_ma_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_ma_window = max(int(atr_n * atr_ma_mult), 2)
    atr_ma = atr.rolling(window=atr_ma_window, min_periods=atr_ma_window).mean()

    donchian_high_entry = high.rolling(window=don_n, min_periods=don_n).max().shift(1)
    donchian_low_exit = low.rolling(window=exit_n, min_periods=exit_n).min().shift(1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_ma": atr_ma,
            "donchian_high_entry": donchian_high_entry,
            "donchian_low_exit": donchian_low_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_n, exit_n, atr_n, atr_ma_mult, max_hold):
    ind = indicators(df, don_n, exit_n, atr_n, atr_ma_mult, max_hold)
    close = df["close"]

    entry_raw = (close > ind["donchian_high_entry"]) & (ind["atr"] > ind["atr_ma"])
    exit_raw = close < ind["donchian_low_exit"]

    entry_raw = entry_raw.fillna(False).to_numpy()
    exit_raw = exit_raw.fillna(False).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_raw[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_raw[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits