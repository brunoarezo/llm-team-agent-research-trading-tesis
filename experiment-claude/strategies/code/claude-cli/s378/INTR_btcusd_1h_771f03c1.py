import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (3, 10, "int"),
    "pre_win": (2, 12, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_entrada, pre_win, hold_bars):
    pre_ret = df["close"].pct_change(periods=pre_win)

    out = pd.DataFrame(index=df.index)
    out["pre_ret"] = pre_ret
    out["hour"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, pre_win, hold_bars):
    idx = df.index
    hour = idx.hour

    pre_ret = df["close"].pct_change(periods=pre_win)

    is_entry_hour = hour == hora_entrada
    weak_prior = pre_ret < 0

    raw_entry = is_entry_hour & weak_prior

    day_key = idx.normalize()
    day_arr = day_key.values
    entry_mask = raw_entry.values.copy()

    seen_days = set()
    for i in range(len(entry_mask)):
        if entry_mask[i]:
            d = day_arr[i]
            if d in seen_days:
                entry_mask[i] = False
            else:
                seen_days.add(d)

    entries = pd.Series(entry_mask, index=idx)

    exits = entries.shift(hold_bars, fill_value=False)

    return entries, exits