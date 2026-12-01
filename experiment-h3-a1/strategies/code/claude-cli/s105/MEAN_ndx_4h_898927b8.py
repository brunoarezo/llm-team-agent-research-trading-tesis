import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_tendencia": (50, 300, "int"),
    "ventana_ma": (10, 60, "int"),
    "k_banda": (1.0, 3.5, "float"),
    "n_caida": (2, 12, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ventana_tendencia, ventana_ma, k_banda, n_caida, hold_max):
    close = df["close"]

    media_tendencia = close.rolling(ventana_tendencia).mean()
    media_ma = close.rolling(ventana_ma).mean()
    desviacion = close.rolling(ventana_ma).std()
    banda_inferior = media_ma - k_banda * desviacion
    retorno_caida = close.pct_change(n_caida)

    out = pd.DataFrame(index=df.index)
    out["media_tendencia"] = media_tendencia
    out["media_ma"] = media_ma
    out["desviacion"] = desviacion
    out["banda_inferior"] = banda_inferior
    out["retorno_caida"] = retorno_caida
    out["tendencia_alcista"] = close > media_tendencia
    out["sobreventa_banda"] = close < banda_inferior
    out["caida_negativa"] = retorno_caida < 0
    return out


def generate_signals(df, ventana_tendencia, ventana_ma, k_banda, n_caida, hold_max):
    close = df["close"]

    ind = indicators(df, ventana_tendencia, ventana_ma, k_banda, n_caida, hold_max)

    condicion_entrada = (
        ind["tendencia_alcista"]
        & ind["sobreventa_banda"]
        & ind["caida_negativa"]
    ).fillna(False)

    cruce_arriba_media = (close > ind["media_ma"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if condicion_entrada.iloc[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = cruce_arriba_media.iloc[i] or barras_en_posicion >= hold_max
            if salir:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits