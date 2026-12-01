import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (10, 80, "int"),
    "zscore_n": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def _spread_z(df_a, df_b, vol_n, zscore_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    vol_a = ret_a.rolling(vol_n, min_periods=vol_n).std()
    vol_b = ret_b.rolling(vol_n, min_periods=vol_n).std()

    norm_ret_a = ret_a / vol_a
    norm_ret_b = ret_b / vol_b

    spread = (norm_ret_a - norm_ret_b).fillna(0.0)
    cum_spread = spread.cumsum()

    mean = cum_spread.rolling(zscore_n, min_periods=zscore_n).mean()
    std = cum_spread.rolling(zscore_n, min_periods=zscore_n).std()

    z = (cum_spread - mean) / std

    return cum_spread, mean, std, z


def indicators(df_a, df_b, vol_n, zscore_n, entry_z, exit_z, hold_max):
    cum_spread, mean, std, z = _spread_z(df_a, df_b, vol_n, zscore_n)

    out = pd.DataFrame(index=df_a.index)
    out["cum_spread"] = cum_spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, vol_n, zscore_n, entry_z, exit_z, hold_max):
    _, _, _, z = _spread_z(df_a, df_b, vol_n, zscore_n)

    n = len(z)
    idx = z.index
    z_vals = z.to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            bars_in_trade = bars_in_trade + 1 if position != 0 else 0
            continue

        if position == 0:
            if zi < -entry_z:
                entries_long[i] = True
                position = 1
                bars_in_trade = 0
            elif zi > entry_z:
                entries_short[i] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if zi >= -exit_z or bars_in_trade >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if zi <= exit_z or bars_in_trade >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_trade = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short