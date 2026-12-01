import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 80, "int"),
    "exit_n": (5, 40, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "stop_atr": (1.5, 6.0, "float"),
    "atr_n": (10, 30, "int"),
}


def indicators(df, entry_n, exit_n, vol_mult, stop_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    entry_channel_high = high.shift(1).rolling(entry_n).max()
    exit_channel_low = low.shift(1).rolling(exit_n).min()

    vol_avg = volume.rolling(50).mean()
    vol_ratio = volume / vol_avg

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    return out


def generate_signals(df, entry_n, exit_n, vol_mult, stop_atr, atr_n):
    close = df["close"]
    ind = indicators(df, entry_n, exit_n, vol_mult, stop_atr, atr_n)

    entries = (close > ind["entry_channel_high"]) & (ind["vol_ratio"] > vol_mult)
    entries = entries.fillna(False)

    channel_exit = (close < ind["exit_channel_low"]).fillna(False)

    atr = ind["atr"]
    n = len(df)
    stop_exit = pd.Series(False, index=df.index)

    in_position = False
    running_max = np.nan

    close_vals = close.values
    atr_vals = atr.values
    entries_vals = entries.values
    channel_exit_vals = channel_exit.values

    for i in range(n):
        if in_position:
            if close_vals[i] > running_max or np.isnan(running_max):
                running_max = close_vals[i]
            current_atr = atr_vals[i]
            if not np.isnan(current_atr) and (running_max - close_vals[i]) > stop_atr * current_atr:
                stop_exit.iloc[i] = True
                in_position = False
                running_max = np.nan
                continue
            if channel_exit_vals[i]:
                in_position = False
                running_max = np.nan
                continue
        else:
            if entries_vals[i]:
                in_position = True
                running_max = close_vals[i]

    exits = (channel_exit | stop_exit).fillna(False)

    return entries, exits