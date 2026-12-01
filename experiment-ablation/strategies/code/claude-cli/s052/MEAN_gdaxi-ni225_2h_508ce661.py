import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (2, 12, "int"),
    "zwin": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "max_hold": (5, 40, "int"),
}


def _align(df_a, df_b):
    idx = df_a.index
    b = df_b.reindex(idx).ffill()
    return df_a, b


def _compute(df_a, df_b, lookback, zwin):
    a, b = _align(df_a, df_b)

    log_ret_a = np.log(a["close"]).diff()
    log_ret_b = np.log(b["close"]).diff()

    r_a = log_ret_a.rolling(lookback).sum()
    r_b = log_ret_b.rolling(lookback).sum()

    mu_a = r_a.rolling(zwin).mean()
    sd_a = r_a.rolling(zwin).std()
    mu_b = r_b.rolling(zwin).mean()
    sd_b = r_b.rolling(zwin).std()

    z_a = (r_a - mu_a) / sd_a.replace(0.0, np.nan)
    z_b = (r_b - mu_b) / sd_b.replace(0.0, np.nan)

    spread = z_a - z_b

    out = pd.DataFrame(index=a.index)
    out["r_gdaxi"] = r_a
    out["r_ni225"] = r_b
    out["z_gdaxi"] = z_a
    out["z_ni225"] = z_b
    out["spread"] = spread
    return out


def indicators(df_a, df_b, lookback, zwin, entry_z, exit_z, max_hold):
    return _compute(df_a, df_b, lookback, zwin)


def generate_signals(df_a, df_b, lookback, zwin, entry_z, exit_z, max_hold):
    data = _compute(df_a, df_b, lookback, zwin)
    spread = data["spread"]
    n = len(spread)

    entries_long = pd.Series(False, index=spread.index)
    exits_long = pd.Series(False, index=spread.index)
    entries_short = pd.Series(False, index=spread.index)
    exits_short = pd.Series(False, index=spread.index)

    position = 0
    entry_idx = None
    values = spread.values

    for i in range(n):
        s = values[i]
        if np.isnan(s):
            continue

        if position == 0:
            if s < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                entry_idx = i
            elif s > entry_z:
                entries_short.iloc[i] = True
                position = -1
                entry_idx = i

        elif position == 1:
            bars_held = i - entry_idx
            if abs(s) < exit_z or bars_held >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                entry_idx = None

        elif position == -1:
            bars_held = i - entry_idx
            if abs(s) < exit_z or bars_held >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                entry_idx = None

    return entries_long, exits_long, entries_short, exits_short