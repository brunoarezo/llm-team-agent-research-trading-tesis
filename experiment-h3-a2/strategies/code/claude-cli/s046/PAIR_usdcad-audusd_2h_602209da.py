import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_n": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _residual(df_a, df_b, lookback):
    # df_a = usdcad, df_b = audusd
    ret_a = df_a["close"] / df_a["close"].shift(lookback) - 1.0
    ret_b = df_b["close"] / df_b["close"].shift(lookback) - 1.0
    # Suma (no diferencia): usdcad y audusd van invertidos respecto al dolar comun
    residual = ret_a + ret_b
    return residual


def indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, hold_max):
    residual = _residual(df_a, df_b, lookback)

    mean = residual.rolling(window=z_n, min_periods=z_n).mean()
    std = residual.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    std_safe = std.replace(0.0, np.nan)

    zscore = (residual - mean) / std_safe

    out = pd.DataFrame(index=df_a.index)
    out["residual"] = residual
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, lookback, z_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, hold_max)
    z = ind["zscore"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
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
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short