import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "exit_n": (5, 30, "int"),
    "atr_period": (7, 30, "int"),
    "atr_stop": (1.5, 6.0, "float"),
}


def indicators(df, don_n, vol_mult, exit_n, atr_period, atr_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_high_prev = high.shift(1).rolling(window=don_n, min_periods=don_n).max()
    donchian_low_exit_prev = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    vol_avg_prev = volume.shift(1).rolling(window=don_n, min_periods=don_n).mean()
    vol_ratio = volume / vol_avg_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_exit_prev"] = donchian_low_exit_prev
    out["vol_avg_prev"] = vol_avg_prev
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    return out


def generate_signals(df, don_n, vol_mult, exit_n, atr_period, atr_stop):
    ind = indicators(df, don_n, vol_mult, exit_n, atr_period, atr_stop)
    close = df["close"]

    breakout_cond = close > ind["donchian_high_prev"]
    volume_cond = ind["vol_ratio"] > vol_mult
    entries = (breakout_cond & volume_cond).fillna(False)

    exit_channel_cond = (close < ind["donchian_low_exit_prev"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()
    exit_channel_arr = exit_channel_cond.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    running_max = np.nan

    for i in range(n):
        if in_position:
            if close_arr[i] > running_max or np.isnan(running_max):
                running_max = close_arr[i]

            atr_val = atr_arr[i]
            stop_hit = (
                not np.isnan(atr_val)
                and not np.isnan(running_max)
                and close_arr[i] < (running_max - atr_stop * atr_val)
            )

            if exit_channel_arr[i] or stop_hit:
                exits_arr[i] = True
                in_position = False
                running_max = np.nan
        else:
            if entries_arr[i]:
                in_position = True
                running_max = close_arr[i]

    entries_out = pd.Series(entries_arr, index=df.index)
    exits_out = pd.Series(exits_arr, index=df.index)
    return entries_out, exits_out