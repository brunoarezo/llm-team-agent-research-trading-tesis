import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (20, 200, "int"),
    "k": (1.0, 3.0, "float"),
    "rev_frac": (0.3, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_vol, k, rev_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    d = ret_a - ret_b
    desv = d.rolling(window=n_vol, min_periods=n_vol).std()

    s = d / desv
    s = s.where(desv > 0)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["desv"] = desv
    out["s"] = s
    return out


def generate_signals(df_a, df_b, n_vol, k, rev_frac, hold_max):
    ind = indicators(df_a, df_b, n_vol, k, rev_frac, hold_max)
    d = ind["d"]
    s = ind["s"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    d_vals = d.values
    s_vals = s.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_idx = -1
    cum_d = 0.0
    entry_dislocation = 0.0

    for i in range(n):
        s_i = s_vals[i]
        d_i = d_vals[i]

        if position == 0:
            if not np.isnan(s_i):
                if s_i < -k:
                    position = 1
                    entry_idx = i
                    entry_dislocation = -d_i if not np.isnan(d_i) else 0.0
                    cum_d = 0.0
                    entries_long.iloc[i] = True
                elif s_i > k:
                    position = -1
                    entry_idx = i
                    entry_dislocation = d_i if not np.isnan(d_i) else 0.0
                    cum_d = 0.0
                    entries_short.iloc[i] = True
        else:
            if not np.isnan(d_i):
                cum_d += d_i if position == 1 else -d_i

            bars_held = i - entry_idx
            recovered = False
            if entry_dislocation > 0:
                recovered = cum_d >= rev_frac * entry_dislocation

            if recovered or bars_held >= hold_max:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                entry_idx = -1
                cum_d = 0.0
                entry_dislocation = 0.0

    return entries_long, exits_long, entries_short, exits_short