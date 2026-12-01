import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (40, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (30, 270, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a / close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desviacion

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z.iloc[i]
        if pd.isna(zi):
            continue

        if posicion == 0:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto