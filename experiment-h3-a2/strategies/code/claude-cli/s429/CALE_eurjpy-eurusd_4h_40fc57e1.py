import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "hold_bars": (3, 40, "int"),
    "ma_len": (10, 300, "int"),
}


def indicators(df_a, df_b, entry_dow, hold_bars, ma_len):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    ratio_ma = ratio.rolling(ma_len, min_periods=ma_len).mean()

    above_ma = ratio > ratio_ma

    idx = df_a.index
    dow = pd.Series(idx.dayofweek, index=idx)

    is_first_bar_of_day = dow != dow.shift(1)
    is_entry_dow_bar = (dow == entry_dow) & is_first_bar_of_day

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["ratio_ma"] = ratio_ma
    out["above_ma"] = above_ma
    out["dow"] = dow
    out["is_entry_dow_bar"] = is_entry_dow_bar

    return out


def generate_signals(df_a, df_b, entry_dow, hold_bars, ma_len):
    ind = indicators(df_a, df_b, entry_dow, hold_bars, ma_len)

    idx = df_a.index
    n = len(idx)

    above_ma = ind["above_ma"].fillna(False).to_numpy()
    is_entry_dow_bar = ind["is_entry_dow_bar"].to_numpy()
    dow = ind["dow"].to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    entry_dow_val = entry_dow

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_new_entry_dow = is_entry_dow_bar[i] and bars_held > 0
            time_exit = bars_held >= hold_bars
            ma_exit = not above_ma[i]

            if time_exit or ma_exit or hit_new_entry_dow:
                exits_long[i] = True
                in_position = False
                bars_held = 0
                # evaluate fresh entry on this same bar if it's a valid entry bar
                if is_entry_dow_bar[i] and above_ma[i]:
                    entries_long[i] = True
                    in_position = True
                    bars_held = 0
        else:
            if is_entry_dow_bar[i] and above_ma[i]:
                entries_long[i] = True
                in_position = True
                bars_held = 0

    entries_long_s = pd.Series(entries_long, index=idx)
    exits_long_s = pd.Series(exits_long, index=idx)
    entries_short_s = pd.Series(entries_short, index=idx)
    exits_short_s = pd.Series(exits_short, index=idx)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s