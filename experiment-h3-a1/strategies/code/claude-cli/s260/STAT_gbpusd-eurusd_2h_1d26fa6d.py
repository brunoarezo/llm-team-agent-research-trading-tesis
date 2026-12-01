import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "imp_n": (2, 12, "int"),
    "std_n": (20, 120, "int"),
    "k": (1.0, 4.0, "float"),
    "uni_ratio": (1.2, 4.0, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df_a, df_b, imp_n, std_n, k, uni_ratio, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(imp_n)
    r_b = log_b - log_b.shift(imp_n)

    d = r_a - r_b
    std_d = d.rolling(std_n).std()

    abs_a = r_a.abs()
    abs_b = r_b.abs()
    eps = 1e-12

    ratio_b_over_a = abs_b / (abs_a + eps)
    ratio_a_over_b = abs_a / (abs_b + eps)

    upper = k * std_d
    lower = -k * std_d
    half_upper = (k / 2.0) * std_d
    half_lower = -(k / 2.0) * std_d

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["std_d"] = std_d
    out["ratio_b_over_a"] = ratio_b_over_a
    out["ratio_a_over_b"] = ratio_a_over_b
    out["upper_band"] = upper
    out["lower_band"] = lower
    out["half_upper_band"] = half_upper
    out["half_lower_band"] = half_lower
    return out


def generate_signals(df_a, df_b, imp_n, std_n, k, uni_ratio, hold_max):
    ind = indicators(df_a, df_b, imp_n, std_n, k, uni_ratio, hold_max)

    d = ind["d"]
    std_d = ind["std_d"]
    lower = ind["lower_band"]
    upper = ind["upper_band"]
    half_lower = ind["half_lower_band"]
    half_upper = ind["half_upper_band"]
    ratio_b_over_a = ind["ratio_b_over_a"]
    ratio_a_over_b = ind["ratio_a_over_b"]

    valid = std_d.notna() & (std_d > 0)

    # Spread BARATO: d muy negativo -> eurusd (b) subio mucho unilateralmente
    # (rE grande y positivo domina, ratio_b_over_a alto) mientras gbpusd (a)
    # se mantuvo relativamente quieto. Se entra largo el spread (largo a, corto b).
    cheap_raw = valid & (d <= lower) & (ratio_b_over_a >= uni_ratio)

    # Spread CARO: condicion simetrica, dislocacion unilateral de gbpusd (a).
    expensive_raw = valid & (d >= upper) & (ratio_a_over_b >= uni_ratio)

    entries_long = cheap_raw & (~expensive_raw)
    entries_short = expensive_raw & (~cheap_raw)

    n = len(d)
    exits_long = pd.Series(False, index=d.index)
    exits_short = pd.Series(False, index=d.index)

    d_vals = d.values
    half_upper_vals = half_upper.values
    half_lower_vals = half_lower.values
    valid_vals = valid.values
    entries_long_vals = entries_long.values
    entries_short_vals = entries_short.values

    exits_long_vals = np.zeros(n, dtype=bool)
    exits_short_vals = np.zeros(n, dtype=bool)

    in_long = False
    in_short = False
    bars_in_long = 0
    bars_in_short = 0

    for i in range(n):
        if in_long:
            bars_in_long += 1
            recovered = valid_vals[i] and (d_vals[i] >= half_upper_vals[i])
            timed_out = bars_in_long >= hold_max
            if recovered or timed_out:
                exits_long_vals[i] = True
                in_long = False
                bars_in_long = 0

        if in_short:
            bars_in_short += 1
            recovered = valid_vals[i] and (d_vals[i] <= half_lower_vals[i])
            timed_out = bars_in_short >= hold_max
            if recovered or timed_out:
                exits_short_vals[i] = True
                in_short = False
                bars_in_short = 0

        if not in_long and not in_short:
            if entries_long_vals[i]:
                in_long = True
                bars_in_long = 0
            elif entries_short_vals[i]:
                in_short = True
                bars_in_short = 0

    exits_long = pd.Series(exits_long_vals, index=d.index)
    exits_short = pd.Series(exits_short_vals, index=d.index)

    entries_long = entries_long & (~entries_short)
    entries_short = entries_short & (~entries_long)

    entries_long = entries_long.fillna(False)
    exits_long = exits_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_short = exits_short.fillna(False)

    return entries_long, exits_long, entries_short, exits_short