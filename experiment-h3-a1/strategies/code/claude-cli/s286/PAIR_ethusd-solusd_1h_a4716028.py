import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = (log_a - log_b).reindex(df_a.index)

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media_movil"] = media
    out["desv_tipica"] = desv
    out["z"] = z
    out["z_prev"] = z.shift(1)

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]
    z_prev = ind["z_prev"]

    idx = df_a.index
    n = len(idx)

    valid = z.notna() & z_prev.notna()

    cross_down = valid & (z < -entry_z) & (z_prev >= -entry_z)
    cross_up = valid & (z > entry_z) & (z_prev <= entry_z)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    z_vals = z.values
    cross_down_vals = cross_down.values
    cross_up_vals = cross_up.values

    for i in range(n):
        zi = z_vals[i]
        z_is_nan = np.isnan(zi)

        if position == 1:
            bars_in_pos += 1
            exit_cond = (not z_is_nan and abs(zi) < exit_z) or (bars_in_pos >= hold_max)
            if exit_cond:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            exit_cond = (not z_is_nan and abs(zi) < exit_z) or (bars_in_pos >= hold_max)
            if exit_cond:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if cross_down_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif cross_up_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto