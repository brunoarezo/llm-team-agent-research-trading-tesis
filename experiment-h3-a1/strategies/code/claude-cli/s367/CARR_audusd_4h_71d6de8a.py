import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (80, 250, "int"),
    "ma_corto": (10, 40, "int"),
    "lookback": (10, 40, "int"),
    "pull_atr": (0.5, 3.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_largo, ma_corto, lookback, pull_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_largo_val = close.rolling(ma_largo).mean()
    ma_corto_val = close.rolling(ma_corto).mean()

    ma_largo_prev = ma_largo_val.shift(ma_largo)
    estructura_alcista = ma_largo_val > ma_largo_prev

    max_lookback = high.rolling(lookback).max()
    retroceso = max_lookback - close

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    retroceso_atr = retroceso / atr

    out = pd.DataFrame(index=df.index)
    out["ma_largo_val"] = ma_largo_val
    out["ma_corto_val"] = ma_corto_val
    out["ma_largo_prev"] = ma_largo_prev
    out["estructura_alcista"] = estructura_alcista.astype(float)
    out["max_lookback"] = max_lookback
    out["atr"] = atr
    out["retroceso_atr"] = retroceso_atr
    out["umbral_pullback"] = pull_atr
    return out


def generate_signals(df, ma_largo, ma_corto, lookback, pull_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_largo_val = close.rolling(ma_largo).mean()
    ma_corto_val = close.rolling(ma_corto).mean()
    ma_largo_prev = ma_largo_val.shift(ma_largo)
    estructura_alcista = ma_largo_val > ma_largo_prev

    max_lookback = high.rolling(lookback).max()
    retroceso = max_lookback - close

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    retroceso_superficial = retroceso < (pull_atr * atr)

    pullback_estructura = (close < ma_corto_val) & (close > ma_largo_val)

    entradas = (
        estructura_alcista
        & pullback_estructura
        & retroceso_superficial
    ).fillna(False)

    objetivo_alcanzado = close > max_lookback.shift(1)
    estructura_rota = close < ma_largo_val

    salidas_condicion = (objetivo_alcanzado | estructura_rota).fillna(False)

    entradas_arr = entradas.to_numpy()
    salidas_cond_arr = salidas_condicion.to_numpy()
    n = len(df)
    salidas_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salidas_cond_arr[i] or barras_en_posicion >= hold_max:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entradas_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    entradas_final = pd.Series(entradas_arr, index=df.index)
    salidas_final = pd.Series(salidas_arr, index=df.index)

    return entradas_final, salidas_final