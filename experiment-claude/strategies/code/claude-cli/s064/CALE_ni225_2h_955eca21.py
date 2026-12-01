import numpy as np
import pandas as pd

PARAM_SPACE = {
    "dia_lo": (0, 4, "int"),
    "dia_hi": (0, 4, "int"),
    "max_caida": (0.0, 0.05, "float"),
    "hold_bars": (2, 15, "int"),
    "tp_frac": (0.005, 0.05, "float"),
}


def indicators(df, dia_lo, dia_hi, max_caida, hold_bars, tp_frac):
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    bar_pos = df.groupby(day).cumcount()
    is_second_bar = bar_pos == 1

    daily = df.groupby(day).agg(day_open=("open", "first"), day_close=("close", "last"))
    daily_return = (daily["day_close"] - daily["day_open"]) / daily["day_open"]
    prev_daily_return = daily_return.shift(1)
    prev_day_return = day_series.map(prev_daily_return)

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    lo = min(dia_lo, dia_hi)
    hi = max(dia_lo, dia_hi)
    day_ok = (weekday >= lo) & (weekday <= hi)
    prev_ok = (prev_day_return >= -max_caida).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday
    out["bar_pos"] = bar_pos
    out["is_second_bar"] = is_second_bar
    out["prev_day_return"] = prev_day_return
    out["day_ok"] = day_ok
    out["prev_ok"] = prev_ok
    return out


def generate_signals(df, dia_lo, dia_hi, max_caida, hold_bars, tp_frac):
    ind = indicators(df, dia_lo, dia_hi, max_caida, hold_bars, tp_frac)

    raw_entry = (ind["is_second_bar"] & ind["day_ok"] & ind["prev_ok"]).fillna(False).to_numpy()
    close = df["close"].to_numpy(dtype=float)
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            ret = close[i] / entry_price - 1.0
            if bars_held >= hold_bars or ret >= tp_frac:
                exits[i] = True
                in_position = False

        if (not in_position) and raw_entry[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entry_idx = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s