import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (7, 10, "int"),
    "act_n": (2, 8, "int"),
    "act_mult": (1.0, 2.5, "float"),
    "act_lookback": (100, 300, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_entrada, act_n, act_mult, act_lookback, hold_bars):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    minute = pd.Series(idx.minute, index=idx)

    is_entry_window = ((hour == hora_entrada) & (minute == 0)).astype(int)

    vol = df["volume"]
    act_ma = vol.rolling(window=act_lookback, min_periods=act_lookback).mean()

    act_sum_prev_n = vol.rolling(window=act_n, min_periods=act_n).sum().shift(1)
    act_ma_prev = act_ma.shift(1)
    act_avg_prev_n = act_sum_prev_n / act_n

    activity_ratio = act_avg_prev_n / act_ma_prev

    out = pd.DataFrame(index=idx)
    out["is_entry_window"] = is_entry_window
    out["activity_ratio"] = activity_ratio
    out["act_ma_prev"] = act_ma_prev
    out["act_avg_prev_n"] = act_avg_prev_n
    return out


def generate_signals(df, hora_entrada, act_n, act_mult, act_lookback, hold_bars):
    ind = indicators(df, hora_entrada, act_n, act_mult, act_lookback, hold_bars)

    activity_ok = ind["activity_ratio"] > act_mult
    entries = (ind["is_entry_window"] == 1) & activity_ok
    entries = entries.fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)

    n = len(df)
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_positions = exit_positions[valid]

    exits.iloc[exit_positions] = True

    return entries, exits