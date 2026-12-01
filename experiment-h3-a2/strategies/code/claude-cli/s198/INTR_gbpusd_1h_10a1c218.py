import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (10, 15, "int"),
    "ancho_ventana": (2, 6, "int"),
    "n_media": (10, 40, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, hora_ini, ancho_ventana, n_media, k_banda, hold_max):
    media = df["close"].rolling(window=n_media, min_periods=n_media).mean()
    desv = df["close"].rolling(window=n_media, min_periods=n_media).std()
    banda_inf = media - k_banda * desv

    hora = df.index.hour
    hora_fin = (hora_ini + ancho_ventana) % 24
    if hora_fin > hora_ini:
        en_ventana = (hora >= hora_ini) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_ini) | (hora < hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["media_movil"] = media
    out["desviacion_tipica"] = desv
    out["banda_inferior"] = banda_inf
    out["en_ventana"] = en_ventana
    out["distancia_banda"] = df["close"] - banda_inf
    return out


def generate_signals(df, hora_ini, ancho_ventana, n_media, k_banda, hold_max):
    ind = indicators(df, hora_ini, ancho_ventana, n_media, k_banda, hold_max)

    condicion_entrada = (
        ind["en_ventana"]
        & (df["close"] < ind["banda_inferior"])
        & ind["media_movil"].notna()
        & ind["desviacion_tipica"].notna()
    )

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = df["close"].values
    media_vals = ind["media_movil"].values
    cond_vals = condicion_entrada.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            media_actual = media_vals[i]
            retorno_media = (not math.isnan(media_actual)) and (close_vals[i] >= media_actual)
            tiempo_agotado = barras_en_posicion >= hold_max
            if retorno_media or tiempo_agotado:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_vals[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entradas, salidas