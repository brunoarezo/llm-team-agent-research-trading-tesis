import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "stale_n": (1, 10, "int"),
    "hold_max": (5, 100, "int"),
}


def _spread_and_z(df_a, df_b, z_win):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    s = np.log(close_a / close_b)
    mean = s.rolling(window=z_win, min_periods=z_win).mean()
    std = s.rolling(window=z_win, min_periods=z_win).std()
    z = (s - mean) / std
    return idx, s, mean, std, z


def indicators(df_a, df_b, z_win, z_in, stale_n, hold_max):
    idx, s, mean, std, z = _spread_and_z(df_a, df_b, z_win)

    above = z > z_in
    below = z < -z_in
    outside = above | below

    # numero de barras consecutivas fuera del umbral (incluyendo la actual)
    grp = (~outside).cumsum()
    streak = outside.groupby(grp).cumcount() + 1
    streak = streak.where(outside, 0)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    out["streak_outside"] = streak
    return out


def generate_signals(df_a, df_b, z_win, z_in, stale_n, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, stale_n, hold_max)
    idx = ind.index
    z = ind["zscore"]
    streak = ind["streak_outside"]

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    streak_vals = streak.values

    fresh_low = (z_vals < -z_in) & (streak_vals <= stale_n) & (streak_vals > 0)
    fresh_high = (z_vals > z_in) & (streak_vals <= stale_n) & (streak_vals > 0)
    valid = ~np.isnan(z_vals)

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        if position == 1:
            bars_in_pos += 1
            if z_vals[i] >= 0 or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z_vals[i] <= 0 or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if fresh_low[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif fresh_high[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto