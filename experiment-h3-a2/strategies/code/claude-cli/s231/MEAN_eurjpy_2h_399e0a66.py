import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_banda": (10, 60, "int"),
    "k_banda": (1.0, 3.5, "float"),
    "n_tendencia": (50, 300, "int"),
    "umbral_tics": (1.2, 4.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n_banda, k_banda, n_tendencia, umbral_tics, hold_max):
    close = df["close"]
    volume = df["volume"]

    media_banda = close.rolling(n_banda).mean()
    retornos = close.pct_change()
    desviacion_retornos = retornos.rolling(n_banda).std()
    banda_inferior = media_banda * (1 - k_banda * desviacion_retornos)

    media_tendencia = close.rolling(n_tendencia).mean()

    volumen_medio = volume.rolling(n_banda).mean()
    ratio_volumen = volume / volumen_medio

    out = pd.DataFrame(index=df.index)
    out["media_banda"] = media_banda
    out["desviacion_retornos"] = desviacion_retornos
    out["banda_inferior"] = banda_inferior
    out["media_tendencia"] = media_tendencia
    out["ratio_volumen"] = ratio_volumen
    out["distancia_banda"] = close - banda_inferior
    out["distancia_tendencia"] = close - media_tendencia
    return out


def generate_signals(df, n_banda, k_banda, n_tendencia, umbral_tics, hold_max):
    close = df["close"]
    ind = indicators(df, n_banda, k_banda, n_tendencia, umbral_tics, hold_max)

    cond_banda = close < ind["banda_inferior"]
    cond_tendencia = close > ind["media_tendencia"]
    cond_tics = ind["ratio_volumen"] > umbral_tics

    entradas = (cond_banda & cond_tendencia & cond_tics).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    media_banda_vals = ind["media_banda"].values
    entradas_vals = entradas.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir_por_media = (
                not np.isnan(media_banda_vals[i]) and close_vals[i] > media_banda_vals[i]
            )
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_media or salir_por_tiempo:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entradas_vals[i]:
                en_posicion = True
                barras_en_posicion = 0

    return entradas, salidas