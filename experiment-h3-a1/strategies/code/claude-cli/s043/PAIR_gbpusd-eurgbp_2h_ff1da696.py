import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (2, 20, "int"),
    "lookback": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_z(df_a, df_b, n_ret, lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a.pct_change(n_ret)
    ret_b = -close_b.pct_change(n_ret)

    spread = (ret_a - ret_b).shift(1)

    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    return spread, mean, std, z


def indicators(df_a, df_b, n_ret, lookback, z_in, z_out, hold_max):
    spread, mean, std, z = _spread_z(df_a, df_b, n_ret, lookback)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = df_a["close"].pct_change(n_ret)
    out["ret_b_neg"] = -df_b["close"].pct_change(n_ret)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_ret, lookback, z_in, z_out, hold_max):
    _, _, _, z = _spread_z(df_a, df_b, n_ret, lookback)

    index = df_a.index
    n = len(index)

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position == 1:
                bars_in_pos += 1
            elif position == -1:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short