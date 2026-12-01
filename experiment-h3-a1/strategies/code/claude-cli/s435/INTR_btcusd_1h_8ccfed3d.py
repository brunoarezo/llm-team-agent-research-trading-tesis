import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "asia_lookback": (4, 16, "int"),
    "max_prev_ret": (0.0, 0.02, "float"),
    "hold_bars": (2, 10, "int"),
    "stop_pct": (-0.08, -0.01, "float"),
}


def indicators(df, entry_hour, asia_lookback, max_prev_ret, hold_bars, stop_pct):
    close = df["close"]

    prev_ret = close.pct_change(asia_lookback)

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["prev_ret"] = prev_ret
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["close"] = close
    return out


def generate_signals(df, entry_hour, asia_lookback, max_prev_ret, hold_bars, stop_pct):
    close = df["close"]
    n = len(df)

    prev_ret = close.pct_change(asia_lookback)
    hour = df.index.hour
    is_entry_hour = (hour == entry_hour)

    cond = is_entry_hour & (prev_ret <= max_prev_ret) & prev_ret.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    cond_vals = cond.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            ret_since_entry = (close_vals[i] / entry_price) - 1.0
            if bars_held >= hold_bars or ret_since_entry < stop_pct:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                continue

        if (not in_position) and cond_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]

    if in_position and entry_idx >= 0 and entry_idx < n - 1:
        exits.iloc[n - 1] = True

    return entries, exits