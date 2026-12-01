import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "div_win": (10, 80, "int"),
    "k_div": (1.0, 3.5, "float"),
    "act_min": (0.8, 2.5, "float"),
    "rev_frac": (0.3, 0.9, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df_a, df_b, div_win, k_div, act_min, rev_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))

    diff = r_a - r_b
    sigma_d = diff.rolling(div_win).std()

    act = r_a.abs() + r_b.abs()
    act_avg = act.rolling(div_win).mean()

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["diff"] = diff
    out["sigma_d"] = sigma_d
    out["act"] = act
    out["act_avg"] = act_avg
    out["div_thresh"] = k_div * sigma_d
    out["act_thresh"] = act_min * act_avg
    return out


def generate_signals(df_a, df_b, div_win, k_div, act_min, rev_frac, hold_max):
    ind = indicators(df_a, df_b, div_win, k_div, act_min, rev_frac, hold_max)

    diff = ind["diff"]
    sigma_d = ind["sigma_d"]
    act = ind["act"]
    act_avg = ind["act_avg"]

    valid = sigma_d.notna() & act_avg.notna() & diff.notna()

    activity_ok = act > (act_min * act_avg)

    # Spread barato: comprar A (df_a = xbrusd) vender B (df_b = xtiusd)
    # cuando diff < -k_div * sigma_d  -> A se quedo rezagado
    cheap_spread = valid & activity_ok & (diff < -k_div * sigma_d)
    # Spread caro: comprar B vender A -> vender el spread (corto)
    expensive_spread = valid & activity_ok & (diff > k_div * sigma_d)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    diff_vals = diff.values
    cheap_vals = cheap_spread.values
    expensive_vals = expensive_spread.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    entry_idx = -1
    entry_div = 0.0
    cum_diff = 0.0

    el = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        d = diff_vals[i]
        if np.isnan(d):
            d_use = 0.0
        else:
            d_use = d

        if position == 0:
            if cheap_vals[i]:
                position = 1
                entry_idx = i
                entry_div = d_use  # negative divergence magnitude
                cum_diff = 0.0
                el[i] = True
            elif expensive_vals[i]:
                position = -1
                entry_idx = i
                entry_div = d_use  # positive divergence magnitude
                cum_diff = 0.0
                es[i] = True
        else:
            bars_held = i - entry_idx
            if bars_held >= 1:
                cum_diff += d_use

            reverted = False
            if position == 1:
                # entry_div is negative; revert means cum_diff moves back up
                # toward positive by at least rev_frac of |entry_div|
                target = -entry_div * rev_frac
                if cum_diff >= target:
                    reverted = True
            else:
                target = -entry_div * rev_frac  # entry_div positive -> target negative
                if cum_diff <= target:
                    reverted = True

            timed_out = bars_held >= hold_max

            if reverted or timed_out:
                if position == 1:
                    xl[i] = True
                else:
                    xs[i] = True
                position = 0
                entry_idx = -1
                entry_div = 0.0
                cum_diff = 0.0

    entries_long = pd.Series(el, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    # Asegurar exclusividad mutua en la misma barra
    both_entries = entries_long & entries_short
    entries_long = entries_long & ~both_entries
    entries_short = entries_short & ~both_entries

    return entries_long, exits_long, entries_short, exits_short