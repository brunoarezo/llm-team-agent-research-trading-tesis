import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (80, 150, "int"),
    "salida_n": (20, 80, "int"),
    "pend_n": (10, 60, "int"),
    "hold_max": (50, 300, "int"),
}


def indicators(df, canal_n, salida_n, pend_n, hold_max):
    close = df["close"]

    canal_alto = close.shift(1).rolling(canal_n).max()
    canal_bajo_salida = close.shift(1).rolling(salida_n).min()

    ma_pend = close.rolling(pend_n).mean()
    ma_pend_ref = ma_pend.shift(pend_n)
    pendiente = ma_pend - ma_pend_ref

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo_salida
    out["ma_pend"] = ma_pend
    out["ma_pend_ref"] = ma_pend_ref
    out["pendiente"] = pendiente
    return out


def generate_signals(df, canal_n, salida_n, pend_n, hold_max):
    ind = indicators(df, canal_n, salida_n, pend_n, hold_max)
    close = df["close"]

    ruptura_alcista = close > ind["canal_alto"]
    pendiente_positiva = ind["pendiente"] > 0

    entradas = (ruptura_alcista & pendiente_positiva).fillna(False)

    ruptura_bajista = (close < ind["canal_bajo_salida"]).fillna(False)

    entradas = entradas.to_numpy(copy=True)
    ruptura_bajista_arr = ruptura_bajista.to_numpy(copy=True)
    n = len(df)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if ruptura_bajista_arr[i] or barras_en_pos >= hold_max:
                salidas[i] = True
                en_posicion = False
                barras_en_pos = 0
            if entradas[i]:
                entradas[i] = False
        else:
            if entradas[i]:
                en_posicion = True
                barras_en_pos = 0

    entradas = pd.Series(entradas, index=df.index)
    salidas = pd.Series(salidas, index=df.index)

    return entradas, salidas