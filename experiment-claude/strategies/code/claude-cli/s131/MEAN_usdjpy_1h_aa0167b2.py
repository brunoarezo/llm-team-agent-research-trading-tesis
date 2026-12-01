import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_media": (10, 40, "int"),
    "k_desv": (1.0, 3.5, "float"),
    "max_barras": (5, 60, "int"),
    "filtro_caida": (1.00, 1.15, "float"),
}


def indicators(df, n_media, k_desv, max_barras, filtro_caida):
    close = df["close"]

    sma = close.rolling(window=n_media, min_periods=n_media).mean()
    std = close.rolling(window=n_media, min_periods=n_media).std()
    banda_inferior = sma - k_desv * std

    close_ref = close.shift(n_media)
    umbral_caida = close_ref / filtro_caida

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "banda_inferior": banda_inferior,
            "close_ref": close_ref,
            "umbral_caida": umbral_caida,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_media, k_desv, max_barras, filtro_caida):
    close = df["close"]
    ind = indicators(df, n_media, k_desv, max_barras, filtro_caida)

    cond_banda = close < ind["banda_inferior"]
    cond_filtro = close > ind["umbral_caida"]
    entry_signal = (cond_banda & cond_filtro).fillna(False)

    sma = ind["sma"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            sma_i = sma.iloc[i]
            salida_media = (not math.isnan(sma_i)) and (close.iloc[i] > sma_i)
            salida_tiempo = bars_in_pos >= max_barras
            if salida_media or salida_tiempo:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if bool(entry_signal.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0

    return entries, exits