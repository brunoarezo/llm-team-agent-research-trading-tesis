import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "media_n": (10, 40, "int"),
    "k": (0.5, 3.0, "float"),
    "tol": (0.01, 0.10, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_down, media_n, k, tol, hold_max):
    close = df["close"]

    media = close.rolling(window=media_n, min_periods=media_n).mean()
    desv = close.rolling(window=media_n, min_periods=media_n).std(ddof=0)
    banda_inferior = media - k * desv

    tendencia_n = media_n * 3
    media_larga = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    bajista = close < close.shift(1)
    racha_bajista = bajista.astype(int).groupby(
        (~bajista).cumsum()
    ).cumsum()

    dist_a_media = close - media
    dist_a_banda = close - banda_inferior
    dist_a_media_larga = close - media_larga * (1 - tol)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inferior"] = banda_inferior
    out["media_larga"] = media_larga
    out["racha_bajista"] = racha_bajista
    out["dist_a_media"] = dist_a_media
    out["dist_a_banda"] = dist_a_banda
    out["dist_a_media_larga"] = dist_a_media_larga
    return out


def generate_signals(df, n_down, media_n, k, tol, hold_max):
    close = df["close"]
    ind = indicators(df, n_down, media_n, k, tol, hold_max)

    racha_ok = ind["racha_bajista"] >= n_down
    bajo_banda = close < ind["banda_inferior"]
    tendencia_ok = close > ind["media_larga"] * (1 - tol)

    datos_validos = (
        ind["media"].notna()
        & ind["banda_inferior"].notna()
        & ind["media_larga"].notna()
    )

    entries = racha_ok & bajo_banda & tendencia_ok & datos_validos
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    media_vals = ind["media"].values
    entries_vals = entries.values

    exit_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            media_actual = media_vals[i]
            reverted = (not math.isnan(media_actual)) and (close_vals[i] > media_actual)
            agotado = barras_en_posicion >= hold_max
            if reverted or agotado:
                exit_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_vals[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits