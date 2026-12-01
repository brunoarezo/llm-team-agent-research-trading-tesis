import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (8, 18, "int"),
    "hold_bars": (1, 6, "int"),
    "sma_len": (0, 200, "int"),
    "max_range_atr": (1.0, 4.0, "float"),
}


def indicators(df, entry_hour, hold_bars, sma_len, max_range_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr24 = tr.rolling(24, min_periods=24).mean()

    bar_range = high - low

    if sma_len and sma_len > 0:
        sma = close.rolling(sma_len, min_periods=sma_len).mean()
    else:
        sma = pd.Series(np.nan, index=df.index)

    hour_match = pd.Series(df.index.hour == entry_hour, index=df.index)

    out = pd.DataFrame({
        "atr24": atr24,
        "bar_range": bar_range,
        "range_over_atr": bar_range / atr24,
        "sma": sma,
        "hour_match": hour_match.astype(float),
    }, index=df.index)
    return out


def generate_signals(df, entry_hour, hold_bars, sma_len, max_range_atr):
    close = df["close"]
    ind = indicators(df, entry_hour, hold_bars, sma_len, max_range_atr)

    hour_match = df.index.hour == entry_hour
    same_day = df.index.normalize()

    range_ok = ind["range_over_atr"] <= max_range_atr

    if sma_len and sma_len > 0:
        sma_ok = close > ind["sma"]
    else:
        sma_ok = pd.Series(True, index=df.index)

    raw_entry = pd.Series(hour_match, index=df.index) & range_ok.fillna(False) & sma_ok.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    day_vals = same_day.values
    raw_entry_vals = raw_entry.values

    in_position = False
    exit_idx = -1
    entry_day = None

    for i in range(n):
        if in_position:
            if i == exit_idx:
                exits[i] = True
                in_position = False
            else:
                continue

        if not in_position and raw_entry_vals[i]:
            entries[i] = True
            in_position = True
            entry_day = day_vals[i]
            target = i + hold_bars
            # cap exit within same session day; if it would spill into next day,
            # exit at last available bar of the same day instead
            j = target
            if j >= n:
                j = n - 1
            while j > i and day_vals[j] != entry_day:
                j -= 1
            if j <= i:
                j = i + 1 if i + 1 < n else i
            exit_idx = j
            if exit_idx == i:
                # no room to exit, force exit next bar if possible, else same bar
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s