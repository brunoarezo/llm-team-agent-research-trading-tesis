import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (5, 30, "int"),
    "a": (0.5, 3.0, "float"),
    "hold_mult": (1.0, 4.0, "float"),
}


def indicators(df, k, a, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr14 = tr.rolling(window=14, min_periods=14).mean()
    atr_prev = atr14.shift(1)

    m = close - close.shift(k)
    accel = m - m.shift(k)
    threshold = a * atr_prev * math.sqrt(k)
    cond = accel >= threshold

    out = pd.DataFrame(
        {
            "atr14": atr14,
            "atr_prev": atr_prev,
            "m": m,
            "accel": accel,
            "threshold": threshold,
            "cond": cond.astype(bool),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, a, hold_mult):
    ind = indicators(df, k, a, hold_mult)
    cond = ind["cond"].fillna(False)
    cross = cond & (~cond.shift(1).fillna(False))

    close = df["close"].values
    atr14 = ind["atr14"].values
    cross_arr = cross.values
    hour = df.index.hour.values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_bars = int(round(hold_mult * k))
    if hold_bars < 1:
        hold_bars = 1

    in_position = False
    pending_entry = False
    pending_exit = False
    entry_idx = -1
    P0 = np.nan
    A0 = np.nan

    for i in range(n):
        if not in_position:
            if pending_entry:
                if hour[i] != 0:
                    entries[i] = True
                    in_position = True
                    pending_entry = False
                    entry_idx = i
                    P0 = close[i]
                    A0 = atr14[i]
            elif cross_arr[i]:
                if hour[i] != 0:
                    entries[i] = True
                    in_position = True
                    entry_idx = i
                    P0 = close[i]
                    A0 = atr14[i]
                else:
                    pending_entry = True
        else:
            if pending_exit:
                if hour[i] != 0:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
            else:
                bars_held = i - entry_idx
                stop_ok = not np.isnan(A0)
                stop_hit = stop_ok and (close[i] <= P0 - 2.5 * A0)
                time_hit = bars_held >= hold_bars
                if stop_hit or time_hit:
                    if hour[i] != 0:
                        exits[i] = True
                        in_position = False
                    else:
                        pending_exit = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s