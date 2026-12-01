import pandas as pd
import numpy as np

PARAM_SPACE = {
    "brk_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "trend_n": (50, 200, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, brk_n, exit_n, vol_mult, trend_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    upper_channel = high.shift(1).rolling(window=brk_n, min_periods=brk_n).max()
    lower_channel = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    vol_sma = volume.rolling(window=50, min_periods=50).mean()
    vol_ratio = volume / vol_sma

    trend_sma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["vol_sma"] = vol_sma
    out["vol_ratio"] = vol_ratio
    out["trend_sma"] = trend_sma
    out["close"] = close
    return out


def generate_signals(df, brk_n, exit_n, vol_mult, trend_n, hold_max):
    ind = indicators(df, brk_n, exit_n, vol_mult, trend_n, hold_max)

    close = df["close"]

    breakout_cond = close > ind["upper_channel"]
    volume_cond = ind["vol_ratio"] > vol_mult
    trend_cond = close > ind["trend_sma"]

    entries = (breakout_cond & volume_cond & trend_cond).fillna(False)

    channel_exit = (close < ind["lower_channel"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entries_arr = entries.to_numpy()
    channel_exit_arr = channel_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if channel_exit_arr[i] or bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits