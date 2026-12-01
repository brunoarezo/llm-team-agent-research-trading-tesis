import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (13, 15, "int"),
    "entry_minute": (0, 45, "int"),
    "k": (0.0, 0.75, "float"),
    "atr_window": (10, 40, "int"),
    "hold_bars": (2, 4, "int"),
}


def _session_day_open(df):
    day = df.index.normalize()
    day_change = day.values != np.roll(day.values, 1)
    day_change[0] = True
    first_open = df["open"].where(day_change).ffill()
    return first_open, day


def indicators(df, entry_hour, entry_minute, k, atr_window, hold_bars):
    first_open, day = _session_day_open(df)

    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()
    atr_pct = atr / df["close"]

    intraday_ret = (df["close"] / first_open) - 1.0

    out = pd.DataFrame(index=df.index)
    out["day"] = day
    out["first_open"] = first_open
    out["atr_pct"] = atr_pct
    out["intraday_ret"] = intraday_ret
    out["threshold"] = -k * atr_pct
    out["drop_condition"] = intraday_ret < out["threshold"]
    out["is_entry_clock"] = (df.index.hour == entry_hour) & (df.index.minute == entry_minute)
    return out


def generate_signals(df, entry_hour, entry_minute, k, atr_window, hold_bars):
    ind = indicators(df, entry_hour, entry_minute, k, atr_window, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    day_vals = ind["day"].values
    is_clock = ind["is_entry_clock"].values
    drop_cond = ind["drop_condition"].fillna(False).values

    entered_days = set()

    i = 0
    while i < n:
        if is_clock[i] and drop_cond[i]:
            current_day = day_vals[i]
            if current_day not in entered_days:
                entered_days.add(current_day)
                entries.iloc[i] = True

                exit_idx = i + hold_bars
                if exit_idx >= n or day_vals[exit_idx] != current_day:
                    j = i + 1
                    last_idx = i
                    while j < n and day_vals[j] == current_day:
                        last_idx = j
                        j += 1
                    exit_idx = last_idx
                exits.iloc[exit_idx] = True
        i += 1

    return entries, exits