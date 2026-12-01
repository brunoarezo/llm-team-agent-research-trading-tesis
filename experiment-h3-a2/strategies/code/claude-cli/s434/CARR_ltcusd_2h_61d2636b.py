import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "decline_bars": (2, 15, "int"),
    "decline_atr": (1.0, 5.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_bars": (4, 40, "int"),
    "stop_atr": (1.5, 7.0, "float"),
}


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def indicators(df, decline_bars, decline_atr, vol_mult, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr = _atr(df, 14)
    atr_safe = atr.replace(0, np.nan)

    r_k = (close - close.shift(decline_bars)) / atr_safe

    vol_avg = volume.rolling(50, min_periods=50).mean()
    vol_ratio = volume / vol_avg.replace(0, np.nan)

    bar_range = (high - low).replace(0, np.nan)
    pos_in_range = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["r_k"] = r_k
    out["vol_ratio"] = vol_ratio
    out["pos_in_range"] = pos_in_range
    return out


def generate_signals(df, decline_bars, decline_atr, vol_mult, hold_bars, stop_atr):
    close = df["close"]
    ind = indicators(df, decline_bars, decline_atr, vol_mult, hold_bars, stop_atr)

    r_k = ind["r_k"]
    vol_ratio = ind["vol_ratio"]
    pos_in_range = ind["pos_in_range"]
    atr = ind["atr"]

    cond_decline = r_k <= -decline_atr
    cond_volume = vol_ratio >= vol_mult
    cond_stabilize = pos_in_range >= 0.25

    valid = r_k.notna() & vol_ratio.notna() & pos_in_range.notna() & atr.notna()

    raw_entry = cond_decline & cond_volume & cond_stabilize & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                continue
        else:
            bars_held = i - entry_idx
            cur_atr = atr_vals[i]
            stop_hit = False
            if not np.isnan(cur_atr) and cur_atr > 0:
                stop_hit = ((close_vals[i] - entry_price) / cur_atr) <= -stop_atr

            time_hit = bars_held >= hold_bars

            if stop_hit or time_hit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits