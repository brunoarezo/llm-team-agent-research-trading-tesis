import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (20, 120, "int"),
    "n_pullback": (5, 30, "int"),
    "n_atr": (7, 30, "int"),
    "k_atr": (0.3, 2.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_tendencia, n_pullback, n_atr, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(n_tendencia).mean()
    sma_tendencia_prev = sma_tendencia.shift(n_tendencia)

    regimen_alcista = (close > sma_tendencia) & (sma_tendencia > sma_tendencia_prev)

    max_pullback = high.rolling(n_pullback).max()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    umbral_retroceso = max_pullback - k_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["sma_tendencia_prev"] = sma_tendencia_prev
    out["regimen_alcista"] = regimen_alcista.astype(float)
    out["max_pullback"] = max_pullback
    out["atr"] = atr
    out["umbral_retroceso"] = umbral_retroceso
    return out


def generate_signals(df, n_tendencia, n_pullback, n_atr, k_atr, hold_max):
    close = df["close"]
    ind = indicators(df, n_tendencia, n_pullback, n_atr, k_atr, hold_max)

    regimen_alcista = ind["regimen_alcista"] > 0.5
    max_pullback = ind["max_pullback"]
    umbral_retroceso = ind["umbral_retroceso"]
    sma_tendencia = ind["sma_tendencia"]

    entrada_cruda = regimen_alcista & (close < umbral_retroceso) & (close > sma_tendencia)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = (
        entrada_cruda.to_numpy()
        & ~entrada_cruda.shift(1, fill_value=False).to_numpy()
    )

    close_arr = close.to_numpy()
    sma_arr = sma_tendencia.to_numpy()
    max_pb_arr = max_pullback.to_numpy()

    en_posicion = False
    barras_en_posicion = 0
    nivel_recuperacion = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida = False
            if not np.isnan(nivel_recuperacion) and close_arr[i] > nivel_recuperacion:
                salida = True
            elif not np.isnan(sma_arr[i]) and close_arr[i] < sma_arr[i]:
                salida = True
            elif barras_en_posicion >= hold_max:
                salida = True

            if salida:
                exits[i] = True
                en_posicion = False
                nivel_recuperacion = np.nan
                barras_en_posicion = 0
        else:
            if valid[i] and not np.isnan(max_pb_arr[i]):
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
                nivel_recuperacion = max_pb_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits