import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (2, 20, "int"),
    "entry_z": (0.5, 4.0, "float"),
    "vol_window": (20, 300, "int"),
    "max_hold": (2, 40, "int"),
}


def _relative_return(df_a, df_b, lookback):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    log_a = np.log(close_a / close_a.shift(lookback))
    log_b = np.log(close_b / close_b.shift(lookback))

    rel_ret = log_a - log_b
    return rel_ret, common_idx


def indicators(df_a, df_b, lookback, entry_z, vol_window, max_hold):
    rel_ret, common_idx = _relative_return(df_a, df_b, lookback)

    vol = rel_ret.rolling(window=vol_window, min_periods=vol_window).std()
    z = rel_ret / vol

    out = pd.DataFrame(index=common_idx)
    out["rel_ret"] = rel_ret
    out["vol"] = vol
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, lookback, entry_z, vol_window, max_hold):
    ind = indicators(df_a, df_b, lookback, entry_z, vol_window, max_hold)
    z = ind["zscore"]
    rel_ret = ind["rel_ret"]

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_held = 0

    z_vals = z.to_numpy()
    rel_vals = rel_ret.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        ri = rel_vals[i]

        if np.isnan(zi) or np.isnan(ri):
            continue

        if position == 0:
            if zi < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif zi > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if ri >= 0 or bars_held >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if ri <= 0 or bars_held >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short