import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (12, 180, "int"),
    "base_window": (120, 1500, "int"),
    "entry_mult": (1.05, 2.2, "float"),
    "exit_mult": (0.7, 1.3, "float"),
    "max_hold": (24, 300, "int"),
}


def _aligned_vol_ratio(df_a, df_b, vol_window, base_window, entry_mult, exit_mult):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ret_a = np.log(a["close"]).diff()
    ret_b = np.log(b["close"]).diff()

    rv_gold = ret_a.rolling(vol_window, min_periods=vol_window).std()
    rv_silver = ret_b.rolling(vol_window, min_periods=vol_window).std()

    vr = rv_silver / rv_gold
    vr = vr.replace([np.inf, -np.inf], np.nan)

    med_vr = vr.rolling(base_window, min_periods=base_window).median()

    upper = med_vr * entry_mult
    lower = med_vr * exit_mult

    out = pd.DataFrame(
        {
            "rv_gold": rv_gold,
            "rv_silver": rv_silver,
            "vr": vr,
            "med_vr": med_vr,
            "upper_thr": upper,
            "lower_thr": lower,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, vol_window, base_window, entry_mult, exit_mult, max_hold):
    return _aligned_vol_ratio(df_a, df_b, vol_window, base_window, entry_mult, exit_mult)


def generate_signals(df_a, df_b, vol_window, base_window, entry_mult, exit_mult, max_hold):
    ind = _aligned_vol_ratio(df_a, df_b, vol_window, base_window, entry_mult, exit_mult)
    idx = ind.index
    n = len(idx)

    vr = ind["vr"].to_numpy()
    upper = ind["upper_thr"].to_numpy()
    lower = ind["lower_thr"].to_numpy()
    valid = ~np.isnan(vr) & ~np.isnan(upper) & ~np.isnan(lower)

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    # state: 0 = flat, 1 = largo spread (long gold / short silver), -1 = corto spread
    state = 0
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        cheap = vr[i] >= upper[i]       # plata paga prima de riesgo -> largo spread
        expensive = vr[i] <= lower[i]   # prima ya cobrada / riesgo normalizado

        if state == 1:
            bars_in_pos += 1
            if expensive or bars_in_pos >= max_hold:
                exits_long_arr[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if cheap or bars_in_pos >= max_hold:
                exits_short_arr[i] = True
                state = 0
                bars_in_pos = 0
        else:
            if cheap:
                entries_long_arr[i] = True
                state = 1
                bars_in_pos = 0
            elif expensive:
                entries_short_arr[i] = True
                state = -1
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=idx)
    exits_long = pd.Series(exits_long_arr, index=idx)
    entries_short = pd.Series(entries_short_arr, index=idx)
    exits_short = pd.Series(exits_short_arr, index=idx)

    return entries_long, exits_long, entries_short, exits_short