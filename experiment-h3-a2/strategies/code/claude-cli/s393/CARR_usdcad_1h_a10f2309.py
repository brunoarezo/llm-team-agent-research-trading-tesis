import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lenta": (80, 350, "int"),
    "ma_rapida": (8, 50, "int"),
    "pendiente_barras": (12, 110, "int"),
    "hold_max": (12, 110, "int"),
}


def indicators(df, ma_lenta, ma_rapida, pendiente_barras, hold_max):
    close = df["close"]

    sma_lenta = close.rolling(ma_lenta).mean()
    sma_rapida = close.rolling(ma_rapida).mean()
    sma_lenta_prev = sma_lenta.shift(pendiente_barras)

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    out["sma_lenta_prev"] = sma_lenta_prev
    out["tendencia_alcista"] = sma_lenta > sma_lenta_prev
    out["retroceso"] = close < sma_rapida
    out["sobre_lenta"] = close > sma_lenta
    return out


def generate_signals(df, ma_lenta, ma_rapida, pendiente_barras, hold_max):
    close = df["close"]

    ind = indicators(df, ma_lenta, ma_rapida, pendiente_barras, hold_max)

    tendencia_alcista = ind["tendencia_alcista"]
    retroceso = ind["retroceso"]
    sobre_lenta = ind["sobre_lenta"]

    entries = (tendencia_alcista & retroceso & sobre_lenta).fillna(False)

    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]

    recupera_rapida = close >= sma_rapida
    pierde_lenta = close < sma_lenta

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0

    entries_arr = entries.to_numpy()
    recupera_arr = recupera_rapida.fillna(False).to_numpy()
    pierde_arr = pierde_lenta.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salida = recupera_arr[i] or pierde_arr[i] or (barras_en_pos >= hold_max)
            if salida:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
        elif entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits