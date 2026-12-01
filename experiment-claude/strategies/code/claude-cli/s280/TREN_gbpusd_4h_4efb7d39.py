import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 30, "int"),
    "n_lenta": (20, 80, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_rapida, n_lenta, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_rapida = close.rolling(n_rapida).mean()
    sma_lenta = close.rolling(n_lenta).mean()

    rango = (high - low)
    rango_rapida = rango.rolling(n_rapida).mean()
    rango_lenta = rango.rolling(n_lenta).mean()

    cruce_arriba = (sma_rapida > sma_lenta) & (sma_rapida.shift(1) <= sma_lenta.shift(1))

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["rango_rapida"] = rango_rapida
    out["rango_lenta"] = rango_lenta
    out["cruce_arriba"] = cruce_arriba
    return out


def generate_signals(df, n_rapida, n_lenta, hold_max):
    close = df["close"]
    ind = indicators(df, n_rapida, n_lenta, hold_max)

    filtro_tendencia = close > ind["sma_lenta"]
    filtro_expansion = ind["rango_rapida"] > ind["rango_lenta"]

    entries = ind["cruce_arriba"] & filtro_tendencia & filtro_expansion
    entries = entries.fillna(False)

    salida_media = close < ind["sma_rapida"]
    salida_media = salida_media.fillna(False)

    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    salida_media_arr = salida_media.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if salida_media_arr[i]:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
            elif barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
            elif entries_arr[i]:
                # ya en posición: una nueva señal de entrada no reabre
                pass
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits