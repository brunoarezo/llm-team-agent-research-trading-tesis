import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lead_bars": (1, 4, "int"),
    "act_mult": (0.5, 1.6, "float"),
    "hold_bars": (1, 4, "int"),
    "take_bps": (5, 25, "float"),
    "stop_bps": (10, 45, "float"),
}


def indicators(df, lead_bars, act_mult, hold_bars, take_bps, stop_bps):
    idx = df.index
    is_gotobi = pd.Series(idx.day % 5 == 0, index=idx)

    time_min = idx.hour * 60 + idx.minute
    fix_window_start = 9 * 60 + 30
    fix_window_end = 10 * 60 + 30
    in_fix_window = pd.Series(
        (time_min >= fix_window_start) & (time_min < fix_window_end), index=idx
    )

    slot_key = pd.Series(time_min, index=idx)

    vol = df["volume"].astype(float)

    avg_vol_slot = pd.Series(index=idx, dtype=float)
    vals = vol.values
    slots = slot_key.values
    days = pd.Series(idx.normalize(), index=idx)

    df_tmp = pd.DataFrame({"vol": vals, "slot": slots, "day": days.values}, index=idx)
    grp = df_tmp.groupby("slot")["vol"]
    avg_vol_slot = grp.transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())

    act_ratio = vol / avg_vol_slot

    out = pd.DataFrame(index=idx)
    out["is_gotobi"] = is_gotobi.astype(float)
    out["in_fix_window"] = in_fix_window.astype(float)
    out["time_min"] = time_min.astype(float)
    out["act_ratio"] = act_ratio
    out["avg_vol_slot"] = avg_vol_slot
    out["volume"] = vol
    return out


def generate_signals(df, lead_bars, act_mult, hold_bars, take_bps, stop_bps):
    ind = indicators(df, lead_bars, act_mult, hold_bars, take_bps, stop_bps)
    idx = df.index
    n = len(idx)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close = df["close"].astype(float).values
    low = df["low"].astype(float).values

    time_min = ind["time_min"].values
    is_gotobi = ind["is_gotobi"].values.astype(bool)
    act_ratio = ind["act_ratio"].values

    fix_window_start = 9 * 60 + 30

    day_arr = idx.normalize()

    entry_idx_list = []

    for i in range(n):
        if not is_gotobi[i]:
            continue
        if np.isnan(act_ratio[i]) or act_ratio[i] < act_mult:
            continue
        t = time_min[i]
        target_entry_time = fix_window_start - lead_bars * 30
        if t < target_entry_time or t >= target_entry_time + 30:
            continue
        entries.iloc[i] = True
        entry_idx_list.append(i)

    take_frac = take_bps / 10000.0
    stop_frac = stop_bps / 10000.0

    for i in entry_idx_list:
        entry_price = close[i]
        entry_day = day_arr[i]
        target_price = entry_price * (1 + take_frac)
        stop_price = entry_price * (1 - stop_frac)

        exit_i = None
        j_max = min(n - 1, i + hold_bars)
        for j in range(i + 1, j_max + 1):
            if day_arr[j] != entry_day:
                exit_i = j - 1 if j - 1 > i else j
                break
            if high := df["high"].astype(float).values[j]:
                pass
            if close[j] >= target_price or low[j] <= stop_price:
                exit_i = j
                break
        if exit_i is None:
            exit_i = j_max
        if exit_i <= i:
            exit_i = min(i + 1, n - 1)
        if exit_i < n:
            exits.iloc[exit_i] = True

    return entries, exits