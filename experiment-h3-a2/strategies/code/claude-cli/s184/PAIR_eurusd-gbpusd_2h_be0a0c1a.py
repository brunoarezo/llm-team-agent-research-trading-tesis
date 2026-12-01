import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (s - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras)
    z_vals = ind["z"].values
    n = len(z_vals)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        estaba_plano = posicion == 0

        if posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= max_barras:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= max_barras:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

        if estaba_plano and posicion == 0:
            if zi < -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

    idx = ind.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )