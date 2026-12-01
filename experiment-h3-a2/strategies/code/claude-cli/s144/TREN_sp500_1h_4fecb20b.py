import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lento": (100, 300, "int"),
    "n_rapido": (10, 50, "int"),
    "atr_n": (7, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_lento, n_rapido, atr_n, k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_lenta = close.rolling(n_lento).mean()
    sma_rapida = close.rolling(n_rapido).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    banda_inferior = sma_rapida - k * atr

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    out["atr"] = atr
    out["banda_inferior"] = banda_inferior
    return out


def generate_signals(df, n_lento, n_rapido, atr_n, k, hold_max):
    close = df["close"]
    ind = indicators(df, n_lento, n_rapido, atr_n, k, hold_max)

    tendencia_alcista = close > ind["sma_lenta"]
    retroceso = close < ind["banda_inferior"]

    entries = (tendencia_alcista & retroceso).fillna(False)
    recuperacion = (close > ind["sma_rapida"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    recuperacion_arr = recuperacion.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if recuperacion_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits