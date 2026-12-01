import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (7, 28, "int"),
    "n_ref": (30, 120, "int"),
    "n_rango": (10, 60, "int"),
    "atr_mult": (1.5, 5.0, "float"),
    "hold_max": (10, 60, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, n_atr, n_ref, n_rango, atr_mult, hold_max):
    atr = _atr(df, n_atr)
    atr_mediana = atr.rolling(window=n_ref, min_periods=n_ref).median()
    compresion = atr < atr_mediana

    maximo_previo = df["high"].shift(1).rolling(window=n_rango, min_periods=n_rango).max()
    ruptura = df["close"] > maximo_previo

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["compresion"] = compresion.astype(float)
    out["maximo_previo"] = maximo_previo
    out["ruptura"] = ruptura.astype(float)
    return out


def generate_signals(df, n_atr, n_ref, n_rango, atr_mult, hold_max):
    ind = indicators(df, n_atr, n_ref, n_rango, atr_mult, hold_max)
    atr = ind["atr"]
    compresion = ind["compresion"] > 0.5
    maximo_previo = ind["maximo_previo"]

    entradas = compresion & (df["close"] > maximo_previo)
    entradas = entradas.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    pico = -np.inf
    close = df["close"].values
    atr_vals = atr.values
    entradas_vals = entradas.values

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if close[i] > pico:
                pico = close[i]

            atr_actual = atr_vals[i]
            trailing_stop = pico - atr_mult * atr_actual if not math.isnan(atr_actual) else -np.inf

            salir = False
            if close[i] < trailing_stop:
                salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
                pico = -np.inf
        else:
            if entradas_vals[i]:
                en_posicion = True
                barras_en_pos = 0
                pico = close[i]

    return entradas, salidas