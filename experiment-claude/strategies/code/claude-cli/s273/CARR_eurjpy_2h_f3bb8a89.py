import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (100, 300, "int"),
    "n_corto": (10, 40, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_largo, n_corto, k, hold_max):
    close = df["close"]

    sma_largo = close.rolling(n_largo).mean()
    sma_corto = close.rolling(n_corto).mean()
    std_corto = close.rolling(n_corto).std()
    banda_inferior = sma_corto - k * std_corto

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["std_corto"] = std_corto
    out["banda_inferior"] = banda_inferior
    out["regimen_carry"] = (close > sma_largo).astype(int)
    out["distancia_banda"] = close - banda_inferior
    return out


def generate_signals(df, n_largo, n_corto, k, hold_max):
    close = df["close"]

    sma_largo = close.rolling(n_largo).mean()
    sma_corto = close.rolling(n_corto).mean()
    std_corto = close.rolling(n_corto).std()
    banda_inferior = sma_corto - k * std_corto

    regimen_carry = close > sma_largo
    debajo_banda = close < banda_inferior
    debajo_banda_prev = debajo_banda.shift(1).fillna(False)

    cruce_reciente = debajo_banda & (~debajo_banda_prev)

    entradas = (regimen_carry & cruce_reciente).fillna(False)

    reingreso_media = close > sma_corto

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas.to_numpy()
    reingreso_arr = reingreso_media.fillna(False).to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if reingreso_arr[i] or barras_en_posicion >= hold_max:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entradas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas