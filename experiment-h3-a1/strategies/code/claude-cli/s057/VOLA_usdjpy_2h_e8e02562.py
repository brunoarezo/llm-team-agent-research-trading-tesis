import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_exp": (1.2, 3.0, "float"),
    "n_ma": (10, 60, "int"),
    "n_ma_corta": (3, 20, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_atr, k_exp, n_ma, n_ma_corta, hold_max):
    rng = df["high"] - df["low"]
    rango_medio = rng.rolling(n_atr).mean()
    media_close = df["close"].rolling(n_ma).mean()
    media_close_corta = df["close"].rolling(n_ma_corta).mean()

    bajista = df["close"] < df["open"]
    expansion = rng > (k_exp * rango_medio)
    debajo_media = df["close"] < media_close

    out = pd.DataFrame(index=df.index)
    out["rango"] = rng
    out["rango_medio"] = rango_medio
    out["ratio_expansion"] = rng / rango_medio
    out["media_close"] = media_close
    out["media_close_corta"] = media_close_corta
    out["bajista"] = bajista.astype(float)
    out["expansion"] = expansion.astype(float)
    out["debajo_media"] = debajo_media.astype(float)
    return out


def generate_signals(df, n_atr, k_exp, n_ma, n_ma_corta, hold_max):
    ind = indicators(df, n_atr, k_exp, n_ma, n_ma_corta, hold_max)

    entries_raw = (
        (ind["expansion"] > 0.5)
        & (ind["bajista"] > 0.5)
        & (ind["debajo_media"] > 0.5)
    )
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close = df["close"].values
    media_corta = ind["media_close_corta"].values
    entradas_raw_arr = entries_raw.values

    for i in range(n):
        if not en_posicion:
            if entradas_raw_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_media = (
                not math.isnan(media_corta[i]) and close[i] > media_corta[i]
            )
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_media or salir_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits