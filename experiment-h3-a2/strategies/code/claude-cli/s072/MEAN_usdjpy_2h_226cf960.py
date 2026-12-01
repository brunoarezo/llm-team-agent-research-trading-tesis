import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_banda": (15, 80, "int"),
    "n_tendencia": (60, 240, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_banda, n_tendencia, k, hold_max):
    close = df["close"]

    media_banda = close.rolling(n_banda).mean()
    desv_banda = close.rolling(n_banda).std()
    banda_inf = media_banda - k * desv_banda

    media_tendencia = close.rolling(n_tendencia).mean()

    deriva_alcista = media_banda > media_tendencia
    retorno_barra = close.pct_change()

    out = pd.DataFrame(index=df.index)
    out["media_banda"] = media_banda
    out["desv_banda"] = desv_banda
    out["banda_inf"] = banda_inf
    out["media_tendencia"] = media_tendencia
    out["deriva_alcista"] = deriva_alcista
    out["retorno_barra"] = retorno_barra
    return out


def generate_signals(df, n_banda, n_tendencia, k, hold_max):
    ind = indicators(df, n_banda, n_tendencia, k, hold_max)
    close = df["close"]

    condicion_entrada = (
        (close < ind["banda_inf"])
        & ind["deriva_alcista"]
        & (ind["retorno_barra"] < 0)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    media_banda = ind["media_banda"]

    for i in range(n):
        if not en_posicion:
            if bool(condicion_entrada.iloc[i]):
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_por_media = (
                not pd.isna(media_banda.iloc[i]) and close.iloc[i] >= media_banda.iloc[i]
            )
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_media or salida_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits