import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "z_entry": (0.8, 3.0, "float"),
    "z_exit": (0.0, 0.8, "float"),
    "imp_frac": (0.2, 0.9, "float"),
    "max_hold": (3, 20, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, imp_frac, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    idx = idx.sort_values()

    ca = close_a.reindex(idx)
    cb = close_b.reindex(idx)

    valid = ca.notna() & cb.notna()
    ca = ca[valid]
    cb = cb[valid]

    r = np.log(ca) - np.log(cb)

    mean = r.rolling(window=lookback, min_periods=lookback).mean().shift(1)
    std = r.rolling(window=lookback, min_periods=lookback).std().shift(1)

    z = (r - mean) / std

    r_prev = r.shift(1)
    jump = (r - r_prev).abs()
    deviation = (r - mean).abs()

    is_impulse = jump >= (imp_frac * deviation)

    out = pd.DataFrame(index=idx)
    out["ratio"] = r
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["jump"] = jump
    out["deviation"] = deviation
    out["is_impulse"] = is_impulse

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, imp_frac, max_hold):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, imp_frac, max_hold)
    idx = ind.index

    z = ind["z"]
    is_impulse = ind["is_impulse"]

    valid = z.notna() & is_impulse.notna()

    # identify last bar of each session (session = calendar day)
    session_day = pd.Series(idx, index=idx).dt.date
    next_day = session_day.shift(-1)
    is_last_bar_of_session = (next_day != session_day) | next_day.isna()
    not_last_bar = ~is_last_bar_of_session

    cheap = (z <= -z_entry) & valid & is_impulse & not_last_bar
    expensive = (z >= z_entry) & valid & is_impulse & not_last_bar

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_held = 0

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    valid_vals = valid.values

    for i in range(n):
        zi = z_vals[i]
        zi_valid = valid_vals[i] and not math.isnan(zi)

        if position == 1:
            bars_held += 1
            exit_cond = (zi_valid and abs(zi) <= z_exit) or (bars_held >= max_hold)
            if exit_cond:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            exit_cond = (zi_valid and abs(zi) <= z_exit) or (bars_held >= max_hold)
            if exit_cond:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

        if position == 0:
            if cheap_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif expensive_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short