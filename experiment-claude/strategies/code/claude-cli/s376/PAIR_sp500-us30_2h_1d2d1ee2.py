import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "min_move": (0.0005, 0.01, "float"),
    "hold_max": (5, 60, "int"),
}


def _compute_zscore(df_a, df_b, z_len):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    mean = log_ratio.rolling(window=z_len, min_periods=z_len).mean()
    std = log_ratio.rolling(window=z_len, min_periods=z_len).std()
    z = (log_ratio - mean) / std
    return log_ratio, mean, std, z


def indicators(df_a, df_b, z_len, z_in, z_out, min_move, hold_max):
    log_ratio, mean, std, z = _compute_zscore(df_a, df_b, z_len)
    expected_move = std * z_in

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    out["expected_move"] = expected_move
    out["move_ok"] = expected_move > min_move
    return out


def generate_signals(df_a, df_b, z_len, z_in, z_out, min_move, hold_max):
    log_ratio, mean, std, z = _compute_zscore(df_a, df_b, z_len)
    expected_move = std * z_in
    move_ok = expected_move > min_move

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    move_ok_vals = move_ok.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        ok = move_ok_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if ok and zi < -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif ok and zi > z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if abs(zi) < z_out or bars_in_trade >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if abs(zi) < z_out or bars_in_trade >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short