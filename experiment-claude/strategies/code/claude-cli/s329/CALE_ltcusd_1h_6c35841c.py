import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (3, 5, "int"),
    "entry_hour": (12, 23, "int"),
    "pre_bars": (2, 12, "int"),
    "hold_bars": (24, 72, "int"),
    "tp_pct": (0.01, 0.08, "float"),
}


def indicators(df, entry_dow, entry_hour, pre_bars, hold_bars, tp_pct):
    close = df["close"]
    dow = df.index.dayofweek.to_series(index=df.index)
    hour = df.index.hour.to_series(index=df.index)

    pre_ret = close.pct_change(pre_bars)

    is_entry_slot = (dow == entry_dow) & (hour == entry_hour)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["pre_ret"] = pre_ret
    out["is_entry_slot"] = is_entry_slot.astype(float)
    return out


def generate_signals(df, entry_dow, entry_hour, pre_bars, hold_bars, tp_pct):
    ind = indicators(df, entry_dow, entry_hour, pre_bars, hold_bars, tp_pct)

    entries = (ind["is_entry_slot"].astype(bool)) & (ind["pre_ret"] <= 0)
    entries = entries.fillna(False)

    close = df["close"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        target_price = entry_price * (1.0 + tp_pct)
        max_j = min(i + hold_bars, n - 1)
        exit_j = max_j
        for j in range(i + 1, max_j + 1):
            if close_vals[j] >= target_price:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits