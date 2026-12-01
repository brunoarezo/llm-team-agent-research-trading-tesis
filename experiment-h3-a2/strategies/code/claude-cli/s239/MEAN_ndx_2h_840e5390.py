import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo": (10, 40, "int"),
    "k": (1.0, 3.5, "float"),
    "mult_tics": (1.2, 3.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, periodo, k, mult_tics, hold_max):
    close = df["close"]
    volume = df["volume"]

    media = close.rolling(periodo).mean()
    desviacion = close.rolling(periodo).std()
    banda_inferior = media - k * desviacion

    mediana_tics = volume.rolling(periodo).median()
    ratio_tics = volume / mediana_tics

    close_bajo_media = close < media

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desviacion"] = desviacion
    out["banda_inferior"] = banda_inferior
    out["mediana_tics"] = mediana_tics
    out["ratio_tics"] = ratio_tics
    out["close_bajo_media"] = close_bajo_media
    return out


def generate_signals(df, periodo, k, mult_tics, hold_max):
    close = df["close"]

    ind = indicators(df, periodo, k, mult_tics, hold_max)
    media = ind["media"]
    banda_inferior = ind["banda_inferior"]
    ratio_tics = ind["ratio_tics"]
    close_bajo_media = ind["close_bajo_media"]

    barra_anterior_bajo_media = close_bajo_media.shift(1).fillna(False).astype(bool)

    condicion_entrada = (
        (close < banda_inferior)
        & (ratio_tics > mult_tics)
        & barra_anterior_bajo_media
    )

    valid = media.notna() & banda_inferior.notna() & ratio_tics.notna()
    entries = (condicion_entrada & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            cruce_arriba = close.iloc[i] > media.iloc[i] if pd.notna(media.iloc[i]) else False
            si_agotado = barras_en_posicion >= hold_max
            if cruce_arriba or si_agotado:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entries.iloc[i]:
            en_posicion = True
            barras_en_posicion = 0

    entries = entries & ~exits

    return entries, exits