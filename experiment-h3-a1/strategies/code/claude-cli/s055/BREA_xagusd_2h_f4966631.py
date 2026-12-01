import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "exit_n": (5, 30, "int"),
    "max_bars": (15, 80, "int"),
}


def indicators(df, donchian_n, vol_mult, vol_n, exit_n, max_bars):
    high = df["high"]
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    donchian_high_prev = high.rolling(donchian_n).max().shift(1)
    donchian_low_exit_prev = low.rolling(exit_n).min().shift(1)

    vol_avg_prev = volume.rolling(vol_n).mean().shift(1)
    vol_ratio = volume / vol_avg_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_exit_prev"] = donchian_low_exit_prev
    out["vol_avg_prev"] = vol_avg_prev
    out["vol_ratio"] = vol_ratio
    out["breakout_condition"] = close > donchian_high_prev
    out["volume_condition"] = vol_ratio > vol_mult
    return out


def generate_signals(df, donchian_n, vol_mult, vol_n, exit_n, max_bars):
    ind = indicators(df, donchian_n, vol_mult, vol_n, exit_n, max_bars)

    entries = (ind["breakout_condition"] & ind["volume_condition"]).fillna(False)

    close = df["close"]
    donchian_low_exit_prev = ind["donchian_low_exit_prev"]
    exit_signal_raw = (close < donchian_low_exit_prev).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_raw_arr = exit_signal_raw.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_raw_arr[i] or bars_in_trade >= max_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits