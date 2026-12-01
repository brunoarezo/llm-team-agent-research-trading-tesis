import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k1": (0.5, 3.0, "float"),
    "low_third": (0.15, 0.45, "float"),
    "m": (1, 3, "int"),
    "exit_break_mult": (0.0, 1.0, "float"),
}


def indicators(df, n, k1, low_third, m, exit_break_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(n).std()

    z = ret / vol.replace(0, np.nan)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_n"] = vol
    out["z"] = z
    out["close_pos"] = close_pos
    out["low_third_thr"] = low_third
    out["k1_thr"] = -k1
    return out


def generate_signals(df, n, k1, low_third, m, exit_break_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(n).std()
    z = ret / vol.replace(0, np.nan)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    condition_drop = z < -k1
    condition_lowclose = close_pos < low_third

    entries = (condition_drop & condition_lowclose).fillna(False)

    entries = entries.astype(bool)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    bars_held = 0
    n_rows = len(df)

    entries_out = np.zeros(n_rows, dtype=bool)
    exits_out = np.zeros(n_rows, dtype=bool)

    ent_vals = entries.values
    high_vals = high.values
    close_vals = close.values

    hold_max_effective = max(m, int(math.ceil(m + exit_break_mult * 4)))

    for i in range(n_rows):
        if not in_position:
            if ent_vals[i]:
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
                bars_held = 0
                entries_out[i] = True
        else:
            bars_held += 1
            hit_target_bar = bars_held >= m
            broke_entry_high = close_vals[i] > entry_high + exit_break_mult * (entry_high - low.values[i] if not math.isnan(low.values[i]) else 0.0)
            forced = bars_held >= hold_max_effective

            if hit_target_bar or broke_entry_high or forced:
                exits_out[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                bars_held = 0

    entries_final = pd.Series(entries_out, index=df.index)
    exits_final = pd.Series(exits_out, index=df.index)

    return entries_final, exits_final