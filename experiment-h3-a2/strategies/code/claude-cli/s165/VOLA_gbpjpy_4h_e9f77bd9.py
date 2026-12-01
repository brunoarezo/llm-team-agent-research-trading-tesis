import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 28, "int"),
    "n_lookback": (100, 300, "int"),
    "pct_compresion": (10.0, 35.0, "float"),
    "n_rango": (5, 25, "int"),
    "mult_objetivo": (1.0, 3.5, "float"),
}


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, n_atr, n_lookback, pct_compresion, n_rango, mult_objetivo):
    atr = _atr(df, n_atr)

    # Percentil rodante del ATR sobre las n_lookback barras previas (excluye la actual)
    atr_prev = atr.shift(1)
    percentil_atr = atr_prev.rolling(window=n_lookback, min_periods=n_lookback).quantile(
        pct_compresion / 100.0
    )

    en_compresion = atr_prev < percentil_atr

    # Máximo de las n_rango barras previas, excluyendo la barra actual
    max_rango_previo = df["high"].shift(1).rolling(window=n_rango, min_periods=n_rango).max()

    ruptura = df["close"] > max_rango_previo

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["percentil_atr"] = percentil_atr
    out["en_compresion"] = en_compresion.astype(float)
    out["max_rango_previo"] = max_rango_previo
    out["ruptura"] = ruptura.astype(float)
    return out


def generate_signals(df, n_atr, n_lookback, pct_compresion, n_rango, mult_objetivo):
    ind = indicators(df, n_atr, n_lookback, pct_compresion, n_rango, mult_objetivo)

    atr = ind["atr"]
    en_compresion = ind["en_compresion"] > 0.5
    ruptura = ind["ruptura"] > 0.5

    entradas_raw = (en_compresion & ruptura).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    idx_valid = ~atr.isna()

    entrada_raw_arr = entradas_raw.values
    atr_arr = atr.values
    idx_valid_arr = idx_valid.values

    n_max_hold = 25

    en_posicion = False
    precio_entrada = 0.0
    atr_entrada = 0.0
    barra_entrada = -1

    for i in range(n):
        if not en_posicion:
            if idx_valid_arr[i] and entrada_raw_arr[i]:
                en_posicion = True
                precio_entrada = close[i]
                atr_entrada = atr_arr[i]
                barra_entrada = i
                entries.iat[i] = True
        else:
            objetivo = precio_entrada + mult_objetivo * atr_entrada
            stop = precio_entrada - 1.0 * atr_entrada
            barras_transcurridas = i - barra_entrada

            salida = False
            if high[i] > objetivo:
                salida = True
            elif close[i] < stop:
                salida = True
            elif barras_transcurridas >= n_max_hold:
                salida = True

            if salida:
                exits.iat[i] = True
                en_posicion = False
                precio_entrada = 0.0
                atr_entrada = 0.0
                barra_entrada = -1

    return entries, exits