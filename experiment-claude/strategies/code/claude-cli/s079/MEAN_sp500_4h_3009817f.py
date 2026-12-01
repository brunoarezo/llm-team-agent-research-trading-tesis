import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (8, 30, "int"),
    "n_larga": (60, 220, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_corta, n_larga, k, hold_max):
    close = df["close"]

    media_corta = close.rolling(n_corta).mean()
    std_corta = close.rolling(n_corta).std()
    media_larga = close.rolling(n_larga).mean()

    banda_inferior = media_corta - k * std_corta

    out = pd.DataFrame(index=df.index)
    out["media_corta"] = media_corta
    out["std_corta"] = std_corta
    out["media_larga"] = media_larga
    out["banda_inferior"] = banda_inferior
    out["close"] = close
    return out


def generate_signals(df, n_corta, n_larga, k, hold_max):
    ind = indicators(df, n_corta, n_larga, k, hold_max)
    close = df["close"]

    condicion_entrada = (close < ind["banda_inferior"]) & (close > ind["media_larga"])

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    media_corta_vals = ind["media_corta"].values
    cond_vals = condicion_entrada.values
    valid = ~ind["media_corta"].isna().values & ~ind["media_larga"].isna().values & ~ind["banda_inferior"].isna().values

    for i in range(len(df)):
        if not valid[i]:
            continue

        if en_posicion:
            barras_en_posicion += 1
            salir_por_media = close_vals[i] >= media_corta_vals[i]
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_media or salir_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entries, exits