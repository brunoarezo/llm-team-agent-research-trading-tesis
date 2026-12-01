import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fix_hour": (10, 18, "int"),
    "pre_window": (2, 6, "int"),
    "pre_move_pct": (0.2, 0.8, "float"),
    "hold_bars": (2, 6, "int"),
    "take_pct": (0.2, 0.5, "float"),
}


def indicators(df, fix_hour, pre_window, pre_move_pct, hold_bars, take_pct):
    close = df["close"]

    pre_fix_return = close.pct_change(pre_window) * 100.0

    hour = df.index.hour
    is_fix_bar = pd.Series(hour == fix_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["pre_fix_return_pct"] = pre_fix_return
    out["is_fix_bar"] = is_fix_bar.astype(float)

    return out


def generate_signals(df, fix_hour, pre_window, pre_move_pct, hold_bars, take_pct):
    close = df["close"]
    ind = indicators(df, fix_hour, pre_window, pre_move_pct, hold_bars, take_pct)

    is_fix_bar = ind["is_fix_bar"] > 0.5
    pre_fix_return_pct = ind["pre_fix_return_pct"]

    entries = is_fix_bar & (pre_fix_return_pct < -pre_move_pct)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    bars_since_entry = -1
    in_position = False

    close_vals = close.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            price_now = close_vals[i]
            take_hit = (price_now - entry_price) / entry_price * 100.0 >= take_pct
            time_hit = bars_since_entry >= hold_bars
            if take_hit or time_hit:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan
                bars_since_entry = -1
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_price = close_vals[i]
            bars_since_entry = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits