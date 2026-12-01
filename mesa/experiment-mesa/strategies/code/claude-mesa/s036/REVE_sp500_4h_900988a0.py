import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "k_win": (4, 20, "int"),
    "thr_t": (0.3, 2.0, "float"),
    "f_max": (0.5, 1.0, "float"),
    "exit_t": (-0.5, 1.0, "float"),
}


def _t_dn_and_f(close, k_win):
    r = np.log(close / close.shift(1))

    sum_rec = r.rolling(k_win).sum()
    std_rec = r.rolling(k_win).std(ddof=1)
    var_rec = std_rec ** 2

    t_dn = sum_rec / (std_rec * math.sqrt(k_win))
    t_dn = t_dn.where((std_rec > 0) & std_rec.notna())

    var_prev = r.shift(k_win).rolling(k_win).var(ddof=1)

    f_ratio = var_rec / var_prev
    f_ratio = f_ratio.where((var_prev > 0) & var_prev.notna() & var_rec.notna())

    return t_dn, f_ratio


def indicators(df, k_win, thr_t, f_max, exit_t):
    close = df["close"]
    t_dn, f_ratio = _t_dn_and_f(close, k_win)

    out = pd.DataFrame(index=df.index)
    out["t_dn"] = t_dn
    out["f_ratio"] = f_ratio
    return out


def generate_signals(df, k_win, thr_t, f_max, exit_t):
    close = df["close"]
    t_dn, f_ratio = _t_dn_and_f(close, k_win)

    cond_drop = t_dn <= -thr_t
    cond_var = f_ratio <= f_max
    qualifies = (cond_drop & cond_var).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            t_dn_i = t_dn.iloc[i]
            recovered = (not pd.isna(t_dn_i)) and (t_dn_i >= exit_t)
            timed_out = bars_held >= k_win

            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
            continue

        # Not in position: check if qualifying bar t allows entry at bar i
        # qualifies.iloc[i-1] means bar (i-1) was the qualifying bar t,
        # and i is "the bar following t" where we enter at the open.
        if i >= 1 and qualifies.iloc[i - 1]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i

    return entries, exits