import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # ventana para media/desv del ratio
    "umbral_z": (1.0, 3.0, "float"),  # z de entrada
    "z_exit": (0.1, 1.5, "float"),    # z de salida (reversion a la media)
    "disloc_n": (2, 20, "int"),       # barras atras para medir el salto reciente del z
    "hold_max": (5, 60, "int"),       # barras maximas en posicion
}


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    return df_a.loc[idx], df_b.loc[idx], idx


def indicators(df_a, df_b, ventana, umbral_z, z_exit, disloc_n, hold_max):
    a, b, idx = _alinear(df_a, df_b)

    ratio = a["close"] / b["close"]
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (ratio - media) / desv.replace(0.0, np.nan)

    z_prev = z.shift(disloc_n)
    z_change = z - z_prev

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "desv": desv,
            "z": z,
            "z_prev": z_prev,
            "z_change": z_change,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_exit, disloc_n, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_exit, disloc_n, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy()
    z_change = ind["z_change"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0
    umbral_disloc = umbral_z / 2.0

    for i in range(n):
        zi = z[i]
        zci = z_change[i]

        if np.isnan(zi) or np.isnan(zci):
            continue

        if position == 0:
            largo_cond = (zi < -umbral_z) and (zci < -umbral_disloc)
            corto_cond = (zi > umbral_z) and (zci > umbral_disloc)

            if largo_cond and not corto_cond:
                entradas_largo[i] = True
                position = 1
                bars_in_trade = 0
            elif corto_cond and not largo_cond:
                entradas_corto[i] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if (abs(zi) < z_exit) or (bars_in_trade >= hold_max):
                salidas_largo[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if (abs(zi) < z_exit) or (bars_in_trade >= hold_max):
                salidas_corto[i] = True
                position = 0
                bars_in_trade = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto