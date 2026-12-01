import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_larga_mult": (2, 8, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, ventana_larga_mult, umbral_z_entrada,
                umbral_z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) + np.log(close_b)

    ventana_larga = int(ventana * ventana_larga_mult)

    media_corta = s.rolling(window=ventana, min_periods=ventana).mean()
    desvest_corta = s.rolling(window=ventana, min_periods=ventana).std()

    media_larga = s.rolling(window=ventana_larga, min_periods=ventana_larga).mean()

    z = (s - media_corta) / desvest_corta

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media_corta"] = media_corta
    out["desvest_corta"] = desvest_corta
    out["media_larga"] = media_larga
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana, ventana_larga_mult, umbral_z_entrada,
                       umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, ventana_larga_mult, umbral_z_entrada,
                      umbral_z_salida, hold_max)

    z = ind["z"]
    s = ind["spread"]
    media_larga = ind["media_larga"]

    valido = z.notna() & media_larga.notna()

    spread_barato = (z < -umbral_z_entrada) & (s > media_larga) & valido
    spread_caro = (z > umbral_z_entrada) & (s < media_larga) & valido

    reversion_centro = z.abs() < umbral_z_salida
    proteccion = z.abs() > 3.0

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    idx = z.index
    for i in range(n):
        if not valido.iloc[i]:
            continue

        if posicion == 0:
            if spread_barato.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif spread_caro.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = reversion_centro.iloc[i] or proteccion.iloc[i] or (barras_en_pos >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto