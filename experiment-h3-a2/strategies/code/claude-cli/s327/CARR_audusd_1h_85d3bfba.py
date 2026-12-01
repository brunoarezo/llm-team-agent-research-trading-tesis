import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (100, 400, "int"),
    "n_corto": (10, 50, "int"),
    "atr_n": (7, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_largo, n_corto, atr_n, k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo = close.rolling(n_largo).mean()
    sma_corto = close.rolling(n_corto).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    banda_inferior = sma_corto - k * atr

    regimen_carry = close > sma_largo
    retroceso = close < banda_inferior

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["atr"] = atr
    out["banda_inferior"] = banda_inferior
    out["regimen_carry"] = regimen_carry
    out["retroceso"] = retroceso
    return out


def generate_signals(df, n_largo, n_corto, atr_n, k, hold_max):
    ind = indicators(df, n_largo, n_corto, atr_n, k, hold_max)
    close = df["close"]

    entries = (ind["regimen_carry"] & ind["retroceso"]).fillna(False)

    recuperacion = (close > ind["sma_corto"]).fillna(False)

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