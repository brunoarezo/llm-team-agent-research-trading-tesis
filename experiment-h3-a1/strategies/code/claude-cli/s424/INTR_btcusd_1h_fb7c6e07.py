import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "hold_bars": (2, 12, "int"),
    "pre_window": (4, 20, "int"),
    "pre_ret_max": (-0.02, 0.0, "float"),
    "stop_pct": (0.02, 0.08, "float"),
}


def indicators(df, entry_hour, hold_bars, pre_window, pre_ret_max, stop_pct):
    close = df["close"]

    pre_ret = close.pct_change(periods=pre_window)

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["pre_ret"] = pre_ret
    out["hour"] = hour
    out["is_entry_hour"] = (hour == entry_hour).astype(int)
    out["pre_weak"] = (pre_ret <= pre_ret_max).astype(int)

    return out


def generate_signals(df, entry_hour, hold_bars, pre_window, pre_ret_max, stop_pct):
    close = df["close"]
    n = len(df)

    ind = indicators(df, entry_hour, hold_bars, pre_window, pre_ret_max, stop_pct)

    is_entry_hour = ind["is_entry_hour"].astype(bool)
    pre_weak = ind["pre_weak"].astype(bool)

    raw_signal = (is_entry_hour & pre_weak).to_numpy()
    close_vals = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_hit = close_vals[i] <= entry_price * (1.0 - stop_pct)
            time_exit = bars_held >= hold_bars

            if stop_hit or time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
            continue

        if raw_signal[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s