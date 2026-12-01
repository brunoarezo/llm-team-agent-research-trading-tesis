import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "disp_mult": (0.7, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, disp_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    ratio_sma = ratio.rolling(z_n, min_periods=z_n).mean()
    ratio_std = ratio.rolling(z_n, min_periods=z_n).std()

    z = (ratio - ratio_sma) / ratio_std

    disp_sma = ratio_std.rolling(z_n, min_periods=z_n).mean()
    disp_filter = ratio_std > (disp_mult * disp_sma)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["ratio_sma"] = ratio_sma
    out["ratio_std"] = ratio_std
    out["z"] = z
    out["disp_sma"] = disp_sma
    out["disp_filter"] = disp_filter
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, disp_mult, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, disp_mult, hold_max)
    z = ind["z"]
    disp_ok = ind["disp_filter"].fillna(False)

    valid = z.notna()

    raw_long_entry = (z < -z_in) & disp_ok & valid
    raw_short_entry = (z > z_in) & disp_ok & valid
    exit_condition = (z.abs() < z_out) & valid

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values
    exit_vals = exit_condition.values
    valid_vals = valid.values

    prev_sign = 0

    for i in range(n):
        if not valid_vals[i]:
            prev_sign = 0
            continue

        current_sign = 1 if z_vals[i] > 0 else (-1 if z_vals[i] < 0 else 0)

        if position == 1:
            bars_in_trade += 1
            sign_flip = (prev_sign != 0) and (current_sign != 0) and (current_sign != prev_sign)
            if exit_vals[i] or sign_flip or bars_in_trade >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            sign_flip = (prev_sign != 0) and (current_sign != 0) and (current_sign != prev_sign)
            if exit_vals[i] or sign_flip or bars_in_trade >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

        if position == 0:
            if raw_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif raw_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0

        prev_sign = current_sign

    return entries_long, exits_long, entries_short, exits_short