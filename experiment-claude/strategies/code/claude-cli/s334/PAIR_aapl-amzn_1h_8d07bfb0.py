import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "barras_max": (5, 100, "int"),
}


def _zscore(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desv
    return log_ratio, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max):
    log_ratio, media, desv, z = _zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_movil"] = media
    out["desviacion"] = desv
    out["zscore"] = z
    out["umbral_z_sup"] = umbral_z
    out["umbral_z_inf"] = -umbral_z
    out["umbral_salida_sup"] = umbral_salida
    out["umbral_salida_inf"] = -umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)

    entradas_largo = z < -umbral_z
    entradas_corto = z > umbral_z

    salidas_largo = z >= -umbral_salida
    salidas_corto = z <= umbral_salida

    z_valido = z.notna()
    entradas_largo = entradas_largo & z_valido
    entradas_corto = entradas_corto & z_valido
    salidas_largo = salidas_largo & z_valido
    salidas_corto = salidas_corto & z_valido

    # Asegurar exclusividad entre entrada larga y corta
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    # Salida forzada por tiempo máximo en posición (barras_max), aplicada
    # de forma causal contando barras desde la última entrada detectada.
    barras_en_largo = pd.Series(0, index=z.index, dtype=int)
    barras_en_corto = pd.Series(0, index=z.index, dtype=int)

    contador_largo = 0
    contador_corto = 0
    en_largo = False
    en_corto = False

    salidas_largo = salidas_largo.copy()
    salidas_corto = salidas_corto.copy()

    idx = z.index
    for i in range(len(idx)):
        fecha = idx[i]

        if en_largo:
            contador_largo += 1
            if contador_largo >= barras_max:
                salidas_largo.loc[fecha] = True

        if en_corto:
            contador_corto += 1
            if contador_corto >= barras_max:
                salidas_corto.loc[fecha] = True

        if en_largo and (salidas_largo.loc[fecha] or entradas_corto.loc[fecha]):
            en_largo = False
            contador_largo = 0

        if en_corto and (salidas_corto.loc[fecha] or entradas_largo.loc[fecha]):
            en_corto = False
            contador_corto = 0

        if not en_largo and entradas_largo.loc[fecha]:
            en_largo = True
            contador_largo = 0

        if not en_corto and entradas_corto.loc[fecha]:
            en_corto = True
            contador_corto = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto