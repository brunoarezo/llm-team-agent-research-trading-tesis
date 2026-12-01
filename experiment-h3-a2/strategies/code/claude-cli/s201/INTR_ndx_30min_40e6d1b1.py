import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "or_bars": (1, 6, "int"),
    "vol_mult": (0.5, 3.0, "float"),
    "vol_n": (5, 40, "int"),
    "hold_max": (2, 12, "int"),
}


def _compute_context(df, or_bars, vol_n):
    day = pd.Series(df.index.normalize(), index=df.index)

    bar_pos = pd.Series(np.nan, index=df.index)
    for _, idx in df.groupby(day).groups.items():
        bar_pos.loc[idx] = np.arange(len(idx))

    or_high = pd.Series(np.nan, index=df.index)
    or_low = pd.Series(np.nan, index=df.index)
    for _, idx in df.groupby(day).groups.items():
        n = len(idx)
        if n <= or_bars:
            continue
        opening = idx[:or_bars]
        h = df.loc[opening, "high"].max()
        l = df.loc[opening, "low"].min()
        rest = idx[or_bars:]
        or_high.loc[rest] = h
        or_low.loc[rest] = l

    vol_avg = df["volume"].rolling(vol_n, min_periods=vol_n).mean().shift(1)
    vol_ratio = df["volume"] / vol_avg

    return day, bar_pos, or_high, or_low, vol_avg, vol_ratio


def indicators(df, or_bars, vol_mult, vol_n, hold_max):
    day, bar_pos, or_high, or_low, vol_avg, vol_ratio = _compute_context(
        df, or_bars, vol_n
    )
    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, or_bars, vol_mult, vol_n, hold_max):
    day, bar_pos, or_high, or_low, vol_avg, vol_ratio = _compute_context(
        df, or_bars, vol_n
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    for _, idx in df.groupby(day).groups.items():
        n = len(idx)
        if n <= or_bars:
            continue

        h = df.loc[idx[:or_bars], "high"].max()
        l = df.loc[idx[:or_bars], "low"].min()

        in_position = False
        entry_pos = None

        for pos in range(or_bars, n):
            label = idx[pos]
            close_px = df.loc[label, "close"]

            if not in_position:
                vr = vol_ratio.loc[label]
                breakout = close_px > h
                enough_volume = (not math.isnan(vr)) and (vr > vol_mult)
                if breakout and enough_volume:
                    entries.loc[label] = True
                    in_position = True
                    entry_pos = pos
            else:
                bars_held = pos - entry_pos
                stop_hit = close_px < l
                timeout_hit = bars_held >= hold_max
                session_close = pos == n - 1
                if stop_hit or timeout_hit or session_close:
                    exits.loc[label] = True
                    in_position = False

        if in_position:
            exits.loc[idx[-1]] = True

    return entries, exits