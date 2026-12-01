import pandas as pd
import numpy as np

PARAM_SPACE = {
    "spike_len": (6, 48, "int"),
    "spike_mult": (1.1, 3.0, "float"),
    "ref_len": (120, 600, "int"),
    "target_rv": (0.4, 2.0, "float"),
    "hold_max": (24, 120, "int"),
}


def indicators(df, spike_len, spike_mult, ref_len, target_rv, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_high = high.rolling(window=spike_len, min_periods=spike_len).max()
    roll_low = low.rolling(window=spike_len, min_periods=spike_len).min()
    rv = roll_high - roll_low

    med = rv.shift(1).rolling(window=ref_len, min_periods=ref_len).median()

    close_up = close > close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["med"] = med
    out["rv_ratio"] = rv / med
    out["close_up"] = close_up.astype(float)

    return out


def generate_signals(df, spike_len, spike_mult, ref_len, target_rv, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, spike_len, spike_mult, ref_len, target_rv, hold_max)
    rv = ind["rv"]
    med = ind["med"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    rv_vals = rv.values
    med_vals = med.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_rv = np.nan

    for t in range(n):
        if not in_position:
            if t < 1:
                continue
            if np.isnan(rv_vals[t]) or np.isnan(med_vals[t]) or med_vals[t] <= 0:
                continue
            cond_spike = rv_vals[t] >= spike_mult * med_vals[t]
            cond_up = close_vals[t] > close_vals[t - 1]
            if cond_spike and cond_up:
                entries.iat[t] = True
                in_position = True
                entry_idx = t
                entry_price = close_vals[t]
                entry_rv = rv_vals[t]
        else:
            bars_held = t - entry_idx
            hit_target = close_vals[t] >= entry_price + target_rv * entry_rv
            hit_stop = close_vals[t] <= entry_price - 0.6 * entry_rv
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iat[t] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_rv = np.nan

    return entries, exits