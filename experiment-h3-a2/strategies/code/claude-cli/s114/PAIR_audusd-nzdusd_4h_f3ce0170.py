import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (100, 400, "int"),
    "entry_z": (1.5, 3.5, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _ratio_stats(df_a, df_b, lookback):
    ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    mu = ratio.rolling(lookback, min_periods=lookback).mean()
    sigma = ratio.rolling(lookback, min_periods=lookback).std()
    return ratio, mu, sigma


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    ratio, mu, sigma = _ratio_stats(df_a, df_b, lookback)
    upper_entry = mu + entry_z * sigma
    lower_entry = mu - entry_z * sigma
    upper_exit = mu + exit_z * sigma
    lower_exit = mu - exit_z * sigma

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["mu"] = mu
    out["sigma"] = sigma
    out["upper_entry"] = upper_entry
    out["lower_entry"] = lower_entry
    out["upper_exit"] = upper_exit
    out["lower_exit"] = lower_exit
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    ratio, mu, sigma = _ratio_stats(df_a, df_b, lookback)
    valid = sigma.notna() & (sigma > 0)

    upper_entry = mu + entry_z * sigma
    lower_entry = mu - entry_z * sigma
    upper_exit = mu + exit_z * sigma
    lower_exit = mu - exit_z * sigma

    n = len(ratio)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    ratio_vals = ratio.values
    valid_vals = valid.values
    lower_entry_vals = lower_entry.values
    upper_entry_vals = upper_entry.values
    lower_exit_vals = lower_exit.values
    upper_exit_vals = upper_exit.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        r = ratio_vals[i]

        if position == 0:
            if r < lower_entry_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif r > upper_entry_vals[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if r >= lower_exit_vals[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if r <= upper_exit_vals[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short