import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 400, "int"),      # ventana larga (barras de 4h) para media/desv del spread
    "z_entrada": (1.0, 3.0, "float"), # umbral de z-score para considerar el spread dislocado
    "umbral_usd": (0.5, 5.0, "float"),# magnitud mínima en USD/barril frente a la media larga
    "z_salida": (0.1, 1.0, "float"),  # z-score al que se considera reabsorbida la dislocación
    "hold_max": (6, 60, "int"),       # barras máximas (4h) que se mantiene la posición
}


def indicators(df_a, df_b, ventana, z_entrada, umbral_usd, z_salida, hold_max):
    spread = df_a["close"] - df_b["close"]
    media = spread.rolling(ventana, min_periods=ventana).mean()
    sigma = spread.rolling(ventana, min_periods=ventana).std()
    sigma_safe = sigma.replace(0.0, np.nan)
    z = (spread - media) / sigma_safe
    abs_dev = (spread - media).abs()

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
            "abs_dev": abs_dev,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, umbral_usd, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, umbral_usd, z_salida, hold_max)
    z = ind["z"]
    abs_dev = ind["abs_dev"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    abs_dev_vals = abs_dev.to_numpy()

    position = 0  # 0 = sin posición, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue
        adi = abs_dev_vals[i]

        if position == 0:
            barato = (zi <= -z_entrada) and (adi >= umbral_usd)
            caro = (zi >= z_entrada) and (adi >= umbral_usd)
            if barato:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif caro:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if (abs(zi) <= z_salida) or (bars_in_pos >= hold_max):
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if (abs(zi) <= z_salida) or (bars_in_pos >= hold_max):
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto