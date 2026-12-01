import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 8, "int"),
    "vol_window": (20, 100, "int"),
    "z_entry": (1.2, 3.0, "float"),
    "ma_exit": (5, 40, "int"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, drop_bars, vol_window, z_entry, ma_exit, hold_max):
    close = df["close"]

    ret_1bar = close.pct_change(1)
    sigma_1bar = ret_1bar.rolling(window=vol_window, min_periods=vol_window).std()
    sigma_scaled = sigma_1bar * np.sqrt(drop_bars)

    ret_k = close / close.shift(drop_bars) - 1.0

    ma_exit_line = close.rolling(window=ma_exit, min_periods=ma_exit).mean()

    bar_idx = pd.Series(np.arange(len(df)), index=df.index)
    day_id = pd.Series(df.index.date, index=df.index)
    bar_in_day = bar_idx - bar_idx.groupby(day_id).transform("min")

    out = pd.DataFrame(index=df.index)
    out["ret_k"] = ret_k
    out["sigma_scaled"] = sigma_scaled
    out["threshold"] = -z_entry * sigma_scaled
    out["ma_exit_line"] = ma_exit_line
    out["bar_in_day"] = bar_in_day
    return out


def generate_signals(df, drop_bars, vol_window, z_entry, ma_exit, hold_max):
    ind = indicators(df, drop_bars, vol_window, z_entry, ma_exit, hold_max)
    close = df["close"]

    valid = ind["sigma_scaled"].notna() & ind["ret_k"].notna() & ind["ma_exit_line"].notna()
    not_first_bar = ind["bar_in_day"] > 0

    entries = (ind["ret_k"] < ind["threshold"]) & valid & not_first_bar
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    above_ma = (close > ind["ma_exit_line"]).to_numpy()
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if above_ma[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits