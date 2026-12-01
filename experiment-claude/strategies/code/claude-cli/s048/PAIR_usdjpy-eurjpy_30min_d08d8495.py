import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_win": (10, 100, "int"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, vol_win, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    mean_a = log_a.rolling(z_win, min_periods=z_win).mean()
    std_a = log_a.rolling(z_win, min_periods=z_win).std()
    mean_b = log_b.rolling(z_win, min_periods=z_win).mean()
    std_b = log_b.rolling(z_win, min_periods=z_win).std()

    std_a_safe = std_a.replace(0.0, np.nan)
    std_b_safe = std_b.replace(0.0, np.nan)

    z_a = (log_a - mean_a) / std_a_safe
    z_b = (log_b - mean_b) / std_b_safe

    spread = z_a - z_b
    spread_mean = spread.rolling(z_win, min_periods=z_win).mean()
    spread_std = spread.rolling(z_win, min_periods=z_win).std()
    spread_std_safe = spread_std.replace(0.0, np.nan)

    z = (spread - spread_mean) / spread_std_safe

    ret_a = log_a.diff()
    vol_realized = ret_a.rolling(vol_win, min_periods=vol_win).std()
    vol_median = vol_realized.rolling(vol_win, min_periods=vol_win).median()

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["vol_realized"] = vol_realized
    out["vol_median"] = vol_median
    out["vol_ok"] = vol_realized < vol_median

    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, vol_win, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, vol_win, hold_max)

    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    valid = z.notna() & ind["vol_realized"].notna() & ind["vol_median"].notna()

    n = len(z)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    vol_ok_vals = vol_ok.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_vals[i]
        cond_vol = vol_ok_vals[i]

        if position == 0:
            if cond_vol and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif cond_vol and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi > -z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi < z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short