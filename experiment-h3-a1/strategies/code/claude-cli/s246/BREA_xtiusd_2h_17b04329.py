import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_don": (10, 60, "int"),
    "n_vol": (5, 40, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "n_exit": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_don, n_vol, mult_vol, n_exit, hold_max):
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    prev_low = df["low"].shift(1)

    donchian_high = prev_close.rolling(window=n_don, min_periods=n_don).max()
    donchian_low_exit = prev_low.rolling(window=n_exit, min_periods=n_exit).min()

    vol_avg = volume.shift(1).rolling(window=n_vol, min_periods=n_vol).mean()
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["mult_vol_threshold"] = mult_vol
    return out


def generate_signals(df, n_don, n_vol, mult_vol, n_exit, hold_max):
    close = df["close"]

    ind = indicators(df, n_don, n_vol, mult_vol, n_exit, hold_max)

    breakout_cond = close > ind["donchian_high"]
    volume_cond = ind["vol_ratio"] > mult_vol

    raw_entries = (breakout_cond & volume_cond).fillna(False)

    exit_donchian = (close < ind["donchian_low_exit"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    raw_entries_arr = raw_entries.to_numpy()
    exit_donchian_arr = exit_donchian.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entries_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_donchian_arr[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits