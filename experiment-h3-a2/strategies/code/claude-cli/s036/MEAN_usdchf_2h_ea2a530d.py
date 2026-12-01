import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo": (15, 80, "int"),
    "umbral_std": (1.0, 3.5, "float"),
    "umbral_volumen": (1.0, 2.5, "float"),
    "barras_salida": (8, 40, "int"),
}


def indicators(df, periodo, umbral_std, umbral_volumen, barras_salida):
    close = df["close"]
    volume = df["volume"]

    media = close.rolling(window=periodo).mean()
    desvio = close.rolling(window=periodo).std()

    banda_inferior = media - umbral_std * desvio
    z_score = (close - media) / desvio

    volumen_medio = volume.rolling(window=periodo).mean()
    volumen_prev = volume.shift(1)
    volumen_medio_prev = volumen_medio.shift(1)
    ratio_volumen_prev = volumen_prev / volumen_medio_prev

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desvio"] = desvio
    out["banda_inferior"] = banda_inferior
    out["z_score"] = z_score
    out["ratio_volumen_prev"] = ratio_volumen_prev
    out["barras_desde_min_periodo"] = np.arange(len(df))

    return out


def generate_signals(df, periodo, umbral_std, umbral_volumen, barras_salida):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, periodo, umbral_std, umbral_volumen, barras_salida)

    datos_suficientes = ind["barras_desde_min_periodo"] >= periodo

    condicion_extremo = close < ind["banda_inferior"]
    condicion_absorcion = close > open_
    condicion_volumen_panico = ind["ratio_volumen_prev"] > umbral_volumen

    entries = (
        datos_suficientes
        & condicion_extremo
        & condicion_absorcion
        & condicion_volumen_panico
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            precio_alcanzo_media = close.iloc[i] >= ind["media"].iloc[i]
            tiempo_agotado = barras_en_posicion >= barras_salida

            if precio_alcanzo_media or tiempo_agotado:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

        if not en_posicion and entries.iloc[i]:
            en_posicion = True
            barras_en_posicion = 0

    return entries, exits