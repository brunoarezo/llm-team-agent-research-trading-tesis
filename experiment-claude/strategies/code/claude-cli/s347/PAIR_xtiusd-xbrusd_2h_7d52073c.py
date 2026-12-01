import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_larga": (100, 500, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "disp_max": (1.1, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, ventana_larga, entry_z, exit_z, disp_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)

    sma_s = s.rolling(window=ventana, min_periods=ventana).mean()
    std_s = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - sma_s) / std_s

    std_long = s.rolling(window=ventana_larga, min_periods=ventana_larga).std()
    disp_ratio = std_s / std_long

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["sma_spread"] = sma_s
    out["std_spread"] = std_s
    out["std_spread_long"] = std_long
    out["disp_ratio"] = disp_ratio
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana, ventana_larga, entry_z, exit_z, disp_max):
    ind = indicators(df_a, df_b, ventana, ventana_larga, entry_z, exit_z, disp_max)
    z = ind["z"]
    disp_ratio = ind["disp_ratio"]

    valid = z.notna() & disp_ratio.notna()
    anchor_ok = disp_ratio < disp_max

    entradas_largo = valid & anchor_ok & (z < -entry_z)
    entradas_corto = valid & anchor_ok & (z > entry_z)

    salidas_largo = valid & (z > -exit_z)
    salidas_corto = valid & (z < exit_z)

    # Exclusividad estricta entre las cuatro señales
    entradas_corto = entradas_corto & ~entradas_largo
    salidas_largo = salidas_largo & ~entradas_largo & ~entradas_corto
    salidas_corto = salidas_corto & ~entradas_largo & ~entradas_corto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto