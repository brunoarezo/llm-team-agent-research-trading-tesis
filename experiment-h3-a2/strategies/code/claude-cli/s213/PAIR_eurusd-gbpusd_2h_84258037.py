import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "vol_floor": (0.0001, 0.01, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ma_n, z_entry, z_exit, vol_floor, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    sma = spread.rolling(window=ma_n, min_periods=ma_n).mean()
    std = spread.rolling(window=ma_n, min_periods=ma_n).std()

    z = (spread - sma) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["sma"] = sma
    out["std"] = std
    out["z"] = z
    out["vol_floor"] = vol_floor
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit

    return out


def generate_signals(df_a, df_b, ma_n, z_entry, z_exit, vol_floor, hold_max):
    ind = indicators(df_a, df_b, ma_n, z_entry, z_exit, vol_floor, hold_max)
    z = ind["z"]
    std = ind["std"]

    valid = z.notna() & std.notna()
    vol_ok = std > vol_floor

    raw_long_entry = valid & vol_ok & (z < -z_entry)
    raw_short_entry = valid & vol_ok & (z > z_entry)

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values
    valid_vals = valid.values

    for i in range(n):
        zi = z_vals[i]
        val_ok = valid_vals[i]

        if position == 0:
            if val_ok and raw_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif val_ok and raw_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            exit_cond = (val_ok and zi > -z_exit) or (bars_in_pos >= hold_max)
            if exit_cond:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            exit_cond = (val_ok and zi < z_exit) or (bars_in_pos >= hold_max)
            if exit_cond:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short