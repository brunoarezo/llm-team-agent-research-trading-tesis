import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "beta_win": (30, 300, "int"),
    "z_win": (15, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_and_zscore(df_a, df_b, beta_win, z_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    idx = log_a.index.intersection(log_b.index)
    log_a = log_a.reindex(idx)
    log_b = log_b.reindex(idx)

    cov = log_a.rolling(beta_win).cov(log_b)
    var_b = log_b.rolling(beta_win).var()
    beta = cov / var_b

    spread = log_a - beta * log_b

    mean = spread.rolling(z_win).mean()
    std = spread.rolling(z_win).std()
    zscore = (spread - mean) / std

    return beta, spread, mean, std, zscore


def indicators(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max):
    beta, spread, mean, std, zscore = _spread_and_zscore(df_a, df_b, beta_win, z_win)

    out = pd.DataFrame(index=zscore.index)
    out["log_close_a"] = np.log(df_a["close"]).reindex(out.index)
    out["log_close_b"] = np.log(df_b["close"]).reindex(out.index)
    out["beta"] = beta
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max):
    beta, spread, mean, std, zscore = _spread_and_zscore(df_a, df_b, beta_win, z_win)

    idx = zscore.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z = zscore.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            reverted = abs(zi) <= z_exit
            timed_out = bars_in_pos >= hold_max

            if position == 1 and (reverted or timed_out):
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (reverted or timed_out):
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short