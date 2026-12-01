import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 16, "int"),
    "umbral_caida": (0.002, 0.02, "float"),
    "hold_bars": (3, 30, "int"),
    "stop_lookback": (1, 5, "int"),
}


def indicators(df, hora_entrada, umbral_caida, hold_bars, stop_lookback):
    idx = df.index

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_midweek_hour = ((dow >= 1) & (dow <= 3) & (hour == hora_entrada)).astype(int)

    daily_close = df["close"].resample("1D").last().ffill()
    daily_ret = daily_close.pct_change()
    prev_day_ret = daily_ret.shift(1)
    prev_day_ret_aligned = prev_day_ret.reindex(idx, method="ffill")

    not_crash = (prev_day_ret_aligned > -umbral_caida).astype(int)

    stop_level = df["low"].shift(1).rolling(window=stop_lookback, min_periods=stop_lookback).min()

    out = pd.DataFrame(index=idx)
    out["is_midweek_hour"] = is_midweek_hour
    out["prev_day_return"] = prev_day_ret_aligned
    out["not_crash"] = not_crash
    out["stop_level"] = stop_level
    return out


def generate_signals(df, hora_entrada, umbral_caida, hold_bars, stop_lookback):
    ind = indicators(df, hora_entrada, umbral_caida, hold_bars, stop_lookback)

    raw_signal = (ind["is_midweek_hour"] == 1) & (ind["not_crash"] == 1) & ind["prev_day_return"].notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    stop_level = ind["stop_level"].values
    raw = raw_signal.values

    in_position = False
    entry_i = -1

    for i in range(n):
        if not in_position:
            if raw[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
        else:
            bars_since_entry = i - entry_i
            hit_time_exit = bars_since_entry >= hold_bars
            hit_stop = (not np.isnan(stop_level[i])) and (close[i] < stop_level[i])

            if hit_time_exit or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1

    return entries, exits