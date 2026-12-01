import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_largo": (100, 300, "int"),
    "sma_rapido": (10, 40, "int"),
    "d": (1.0, 3.0, "float"),
    "pendiente_barras_frac": (2, 8, "int"),
    "hold_max": (20, 150, "int"),
}


def indicators(df, sma_largo, sma_rapido, d, pendiente_barras_frac, hold_max):
    close = df["close"]

    sma_l = close.rolling(sma_largo).mean()
    sma_r = close.rolling(sma_rapido).mean()
    std_r = close.rolling(sma_rapido).std()

    banda_inferior = sma_r - d * std_r

    lookback = max(1, sma_largo // pendiente_barras_frac)
    sma_l_prev = sma_l.shift(lookback)
    sma_l_creciente = sma_l > sma_l_prev

    tendencia_intacta = (close > sma_l) & sma_l_creciente

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_l
    out["sma_rapido"] = sma_r
    out["std_rapido"] = std_r
    out["banda_inferior"] = banda_inferior
    out["sma_largo_prev"] = sma_l_prev
    out["tendencia_intacta"] = tendencia_intacta.astype(float)

    return out


def generate_signals(df, sma_largo, sma_rapido, d, pendiente_barras_frac, hold_max):
    close = df["close"]
    ind = indicators(df, sma_largo, sma_rapido, d, pendiente_barras_frac, hold_max)

    tendencia_intacta = ind["tendencia_intacta"] > 0
    disparo_pullback = close < ind["banda_inferior"]

    entradas_raw = tendencia_intacta & disparo_pullback
    entradas_raw = entradas_raw.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    sma_r_vals = ind["sma_rapido"].values
    sma_l_vals = ind["sma_largo"].values
    close_vals = close.values
    entradas_raw_vals = entradas_raw.values

    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_raw_vals[i]:
                entradas_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            c = close_vals[i]
            sr = sma_r_vals[i]
            sl = sma_l_vals[i]

            salir = False
            if not np.isnan(sr) and c > sr:
                salir = True
            elif not np.isnan(sl) and c < sl:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True

            if salir:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_arr, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas