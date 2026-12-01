import pandas as pd
import numpy as np


PARAM_SPACE = {
    "ventana_z": (10, 60, "int"),
    "ventana_larga": (100, 400, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "factor_deriva": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana_z, ventana_larga, umbral_z, factor_deriva, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_cociente = np.log(close_a) - np.log(close_b)

    media_corta = log_cociente.rolling(ventana_z).mean()
    std_corta = log_cociente.rolling(ventana_z).std()
    z = (log_cociente - media_corta) / std_corta

    media_larga = log_cociente.rolling(ventana_larga).mean()
    std_larga = log_cociente.rolling(ventana_larga).std()

    deriva_abs = (media_corta - media_larga).abs()
    limite_deriva = factor_deriva * std_larga
    sin_deriva = deriva_abs < limite_deriva

    out = pd.DataFrame(index=idx)
    out["log_cociente"] = log_cociente
    out["media_corta"] = media_corta
    out["std_corta"] = std_corta
    out["z"] = z
    out["media_larga"] = media_larga
    out["std_larga"] = std_larga
    out["deriva_abs"] = deriva_abs
    out["limite_deriva"] = limite_deriva
    out["sin_deriva"] = sin_deriva.astype(float)
    return out


def generate_signals(df_a, df_b, ventana_z, ventana_larga, umbral_z, factor_deriva, hold_max):
    ind = indicators(df_a, df_b, ventana_z, ventana_larga, umbral_z, factor_deriva, hold_max)
    idx = ind.index

    z_vals = ind["z"].values
    sd_vals = (ind["sin_deriva"] > 0.5).values

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    umbral_salida_regimen = umbral_z + 1.5
    umbral_salida_centro = 0.25

    posicion = 0
    barra_entrada = -1

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        sdi = sd_vals[i]

        if posicion == 0:
            if sdi and zi < -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barra_entrada = i
            elif sdi and zi > umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barra_entrada = i

        elif posicion == 1:
            barras_transcurridas = i - barra_entrada
            if (abs(zi) < umbral_salida_centro or
                    abs(zi) > umbral_salida_regimen or
                    barras_transcurridas >= hold_max):
                salidas_largo[i] = True
                posicion = 0
                barra_entrada = -1

        elif posicion == -1:
            barras_transcurridas = i - barra_entrada
            if (abs(zi) < umbral_salida_centro or
                    abs(zi) > umbral_salida_regimen or
                    barras_transcurridas >= hold_max):
                salidas_corto[i] = True
                posicion = 0
                barra_entrada = -1

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto