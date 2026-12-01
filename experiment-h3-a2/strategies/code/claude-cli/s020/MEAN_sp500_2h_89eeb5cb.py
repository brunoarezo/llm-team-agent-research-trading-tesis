import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (100, 300, "int"),
    "n_banda": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_largo, n_banda, k, hold_max):
    close = df["close"]

    sma_largo = close.rolling(n_largo).mean()
    sma_banda = close.rolling(n_banda).mean()
    std_banda = close.rolling(n_banda).std()
    banda_inferior = sma_banda - k * std_banda

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_banda"] = sma_banda
    out["std_banda"] = std_banda
    out["banda_inferior"] = banda_inferior
    out["tendencia_alcista"] = close > sma_largo
    out["desviacion_bajista"] = close < banda_inferior

    return out


def generate_signals(df, n_largo, n_banda, k, hold_max):
    close = df["close"]
    ind = indicators(df, n_largo, n_banda, k, hold_max)

    tendencia_alcista = ind["tendencia_alcista"]
    desviacion_bajista = ind["desviacion_bajista"]
    sma_banda = ind["sma_banda"]

    entradas_raw = (tendencia_alcista & desviacion_bajista).fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    sma_banda_vals = sma_banda.values
    entradas_raw_vals = entradas_raw.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            retorno_a_media = (
                not np.isnan(sma_banda_vals[i]) and close_vals[i] > sma_banda_vals[i]
            )
            tiempo_agotado = barras_en_posicion >= hold_max
            if retorno_a_media or tiempo_agotado:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entradas_raw_vals[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entradas, salidas