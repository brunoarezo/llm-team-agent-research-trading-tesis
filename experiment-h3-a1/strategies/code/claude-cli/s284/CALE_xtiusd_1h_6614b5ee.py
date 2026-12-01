import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "entry_hour": (0, 20, "int"),
    "pre_n": (3, 30, "int"),
    "hold_bars": (5, 60, "int"),
    "stop_pct": (0.5, 5.0, "float"),
}


def indicators(df, entry_dow, entry_hour, pre_n, hold_bars, stop_pct):
    close = df["close"]

    dow = df.index.dayofweek.to_series(index=df.index)
    hour = df.index.hour.to_series(index=df.index)

    pre_return = close.pct_change(pre_n)

    is_dow_hour_match = (dow == entry_dow) & (hour >= entry_hour)
    prev_match = is_dow_hour_match.shift(1).fillna(False).astype(bool)
    first_match_of_week = is_dow_hour_match & (~prev_match)

    out = pd.DataFrame(index=df.index)
    out["pre_return"] = pre_return
    out["is_dow_hour_match"] = is_dow_hour_match.astype(float)
    out["first_match_of_week"] = first_match_of_week.astype(float)

    return out


def generate_signals(df, entry_dow, entry_hour, pre_n, hold_bars, stop_pct):
    close = df["close"]
    n = len(df)

    ind = indicators(df, entry_dow, entry_hour, pre_n, hold_bars, stop_pct)
    pre_return = ind["pre_return"]
    first_match_of_week = ind["first_match_of_week"].astype(bool)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    candidate = (first_match_of_week & (pre_return < 0)).values

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if candidate[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
        else:
            bars_held = i - entry_idx
            cum_ret = (close_vals[i] / entry_price) - 1.0
            hit_time_stop = bars_held >= hold_bars
            hit_loss_stop = cum_ret <= -(stop_pct / 100.0)

            if hit_time_stop or hit_loss_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits