import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "move_len": (3, 30, "int"),
    "leg_ratio": (1.2, 4.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_len, z_in, move_len, leg_ratio, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b_inv = -np.log(close_b)  # log(1/usdcad) = -log(usdcad)

    spread = log_a - log_b_inv

    mean = spread.rolling(z_len).mean()
    std = spread.rolling(z_len).std()
    zscore = (spread - mean) / std.replace(0.0, np.nan)

    ret_a = log_a - log_a.shift(move_len)
    ret_b = log_b_inv - log_b_inv.shift(move_len)

    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    denom_a = abs_ret_b.replace(0.0, np.nan)
    denom_b = abs_ret_a.replace(0.0, np.nan)

    ratio_a_over_b = abs_ret_a / denom_a
    ratio_b_over_a = abs_ret_b / denom_b

    idiosyncratic = (ratio_a_over_b >= leg_ratio) | (ratio_b_over_a >= leg_ratio)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["ratio_a_over_b"] = ratio_a_over_b
    out["ratio_b_over_a"] = ratio_b_over_a
    out["idiosyncratic"] = idiosyncratic

    return out


def generate_signals(df_a, df_b, z_len, z_in, move_len, leg_ratio, hold_max):
    ind = indicators(df_a, df_b, z_len, z_in, move_len, leg_ratio, hold_max)
    zscore = ind["zscore"]
    idiosyncratic = ind["idiosyncratic"]

    index = df_a.index
    n = len(index)

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    z_valid = zscore.notna()

    raw_long_entry = z_valid & idiosyncratic & (zscore < -z_in)
    raw_short_entry = z_valid & idiosyncratic & (zscore > z_in)

    z_prev = zscore.shift(1)
    cross_zero = z_valid & z_prev.notna() & (
        ((z_prev < 0) & (zscore >= 0)) | ((z_prev > 0) & (zscore <= 0))
    )

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    zscore_vals = zscore.values
    long_entry_vals = raw_long_entry.values
    short_entry_vals = raw_short_entry.values
    cross_zero_vals = cross_zero.values

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if long_entry_vals[i]:
                entries_long_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i]:
                entries_short_arr[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if cross_zero_vals[i] or bars_in_pos >= hold_max:
                exits_long_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if cross_zero_vals[i] or bars_in_pos >= hold_max:
                exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=index)
    exits_long = pd.Series(exits_long_arr, index=index)
    entries_short = pd.Series(entries_short_arr, index=index)
    exits_short = pd.Series(exits_short_arr, index=index)

    return entries_long, exits_long, entries_short, exits_short