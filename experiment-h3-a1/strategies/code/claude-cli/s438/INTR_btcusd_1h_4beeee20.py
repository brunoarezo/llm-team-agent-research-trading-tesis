import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "asia_lookback_bars": (4, 16, "int"),
    "drop_threshold_pct": (0.2, 2.0, "float"),
    "hold_bars": (4, 20, "int"),
    "take_pct": (0.5, 3.0, "float"),
}


def indicators(df, entry_hour, asia_lookback_bars, drop_threshold_pct, hold_bars, take_pct):
    close = df["close"]

    asia_return_pct = (close / close.shift(asia_lookback_bars) - 1.0) * 100.0

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["asia_return_pct"] = asia_return_pct
    out["is_entry_hour"] = is_entry_hour
    out["drop_threshold_pct"] = drop_threshold_pct
    out["take_pct"] = take_pct
    return out


def generate_signals(df, entry_hour, asia_lookback_bars, drop_threshold_pct, hold_bars, take_pct):
    close = df["close"]
    n = len(df)

    ind = indicators(df, entry_hour, asia_lookback_bars, drop_threshold_pct, hold_bars, take_pct)
    asia_return_pct = ind["asia_return_pct"]
    is_entry_hour = ind["is_entry_hour"]

    entries = (is_entry_hour & (asia_return_pct < -drop_threshold_pct)).fillna(False)

    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy(dtype=float)
    entries_arr = entries.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            ret_pct = (close_arr[i] / entry_price - 1.0) * 100.0
            time_exit = bars_held >= hold_bars
            take_exit = ret_pct >= take_pct
            if time_exit or take_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]

    return entries, exits