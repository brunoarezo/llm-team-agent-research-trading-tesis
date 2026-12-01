import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_alto": (10, 60, "int"),
    "n_bajo": (5, 30, "int"),
    "ma_tendencia": (30, 150, "int"),
    "pendiente_n": (3, 20, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_alto, n_bajo, ma_tendencia, pendiente_n, hold_max):
    close = df["close"]

    canal_alto = close.shift(1).rolling(n_alto).max()
    canal_bajo = close.shift(1).rolling(n_bajo).min()

    ma = close.rolling(ma_tendencia).mean()
    pendiente_ma = ma - ma.shift(pendiente_n)

    ruptura_alcista = close - canal_alto
    ruptura_bajista = close - canal_bajo

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo"] = canal_bajo
    out["ma_tendencia"] = ma
    out["pendiente_ma"] = pendiente_ma
    out["ruptura_alcista"] = ruptura_alcista
    out["ruptura_bajista"] = ruptura_bajista
    return out


def generate_signals(df, n_alto, n_bajo, ma_tendencia, pendiente_n, hold_max):
    close = df["close"]
    ind = indicators(df, n_alto, n_bajo, ma_tendencia, pendiente_n, hold_max)

    cond_ruptura = close > ind["canal_alto"]
    cond_tendencia = (close > ind["ma_tendencia"]) & (ind["pendiente_ma"] > 0)

    entradas_raw = (cond_ruptura & cond_tendencia).fillna(False)
    salida_canal_raw = (close < ind["canal_bajo"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas_raw.to_numpy()
    salida_arr = salida_canal_raw.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entradas_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_arr[i] or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits