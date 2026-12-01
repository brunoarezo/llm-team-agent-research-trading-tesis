import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 60, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_frac": (0.1, 0.7, "float"),
    "hold_max": (4, 60, "int"),
    "min_corr": (0.1, 0.8, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_frac, hold_max, min_corr):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    mean_a = log_a.rolling(ventana).mean()
    std_a = log_a.rolling(ventana).std()
    mean_b = log_b.rolling(ventana).mean()
    std_b = log_b.rolling(ventana).std()

    z_a = (log_a - mean_a) / std_a
    z_b = (log_b - mean_b) / std_b
    spread_z = z_a - z_b

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    rolling_corr = ret_a.rolling(ventana).corr(ret_b)

    exit_z = entry_z * exit_frac

    out = pd.DataFrame(index=close_a.index)
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread_z"] = spread_z
    out["rolling_corr"] = rolling_corr
    out["entry_z"] = entry_z
    out["exit_z"] = exit_z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_frac, hold_max, min_corr):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_frac, hold_max, min_corr)
    spread_z = ind["spread_z"].values
    corr = ind["rolling_corr"].values
    exit_z = entry_z * exit_frac
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        z = spread_z[i]
        c = corr[i]
        valid = not (math.isnan(z) or math.isnan(c))

        if position == 0:
            if valid and z < -entry_z and c > min_corr:
                entradas_largo.iloc[i] = True
                position = 1
                bars_held = 0
            elif valid and z > entry_z and c > min_corr:
                entradas_corto.iloc[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            reversion = valid and abs(z) < exit_z
            # el giro directo hacia el lado contrario se cierra en la MISMA barra,
            # sin esperar a que el z-score pase primero por la banda de salida
            flipped = valid and z > entry_z
            timeout = bars_held >= hold_max
            if reversion or flipped or timeout or not valid:
                salidas_largo.iloc[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            reversion = valid and abs(z) < exit_z
            flipped = valid and z < -entry_z
            timeout = bars_held >= hold_max
            if reversion or flipped or timeout or not valid:
                salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto