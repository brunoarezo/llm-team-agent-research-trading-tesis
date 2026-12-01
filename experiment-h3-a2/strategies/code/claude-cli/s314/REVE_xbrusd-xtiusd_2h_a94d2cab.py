import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)

    spread = close_a - close_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    mediana_vol = desv.rolling(window=500, min_periods=ventana).median()
    filtro_regimen = desv < (3.0 * mediana_vol)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_vol"] = mediana_vol
    out["filtro_regimen"] = filtro_regimen

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    idx = ind.index

    z = ind["z"]
    filtro_regimen = ind["filtro_regimen"].fillna(False)

    z_valid = z.notna()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    raw_entrada_largo = (z < -umbral_entrada) & filtro_regimen & z_valid
    raw_entrada_corto = (z > umbral_entrada) & filtro_regimen & z_valid

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    raw_long = raw_entrada_largo.values
    raw_short = raw_entrada_corto.values
    valid_vals = z_valid.values

    out_entradas_largo = np.zeros(len(idx), dtype=bool)
    out_salidas_largo = np.zeros(len(idx), dtype=bool)
    out_entradas_corto = np.zeros(len(idx), dtype=bool)
    out_salidas_corto = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zi = z_vals[i]
        vi = valid_vals[i]

        if posicion == 1:
            barras_en_posicion += 1
            salir = False
            if vi and abs(zi) < umbral_salida:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            elif vi and abs(zi) > umbral_stop:
                salir = True
            if salir:
                out_salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            salir = False
            if vi and abs(zi) < umbral_salida:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            elif vi and abs(zi) > umbral_stop:
                salir = True
            if salir:
                out_salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if raw_long[i]:
                out_entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif raw_short[i]:
                out_entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(out_entradas_largo, index=idx)
    salidas_largo = pd.Series(out_salidas_largo, index=idx)
    entradas_corto = pd.Series(out_entradas_corto, index=idx)
    salidas_corto = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto