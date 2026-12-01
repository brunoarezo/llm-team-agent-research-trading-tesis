import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (60, 500, "int"),
    "z_in": (1.5, 4.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_z(df_a, df_b, z_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    mean = s.rolling(window=z_n, min_periods=z_n).mean()
    std = s.rolling(window=z_n, min_periods=z_n).std()
    z = (s - mean) / std
    return s, mean, std, z


def indicators(df_a, df_b, z_n, z_in, z_exit, hold_max):
    s, mean, std, z = _spread_z(df_a, df_b, z_n)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_exit, hold_max):
    s, mean, std, z = _spread_z(df_a, df_b, z_n)
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        z_prev = z_vals[i - 1] if i > 0 else np.nan

        if position == 0:
            crossed_in_long = (not np.isnan(z_prev)) and (z_prev >= -z_in) and (zi < -z_in)
            crossed_in_short = (not np.isnan(z_prev)) and (z_prev <= z_in) and (zi > z_in)

            if crossed_in_long:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif crossed_in_short:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) <= z_exit or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) <= z_exit or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto