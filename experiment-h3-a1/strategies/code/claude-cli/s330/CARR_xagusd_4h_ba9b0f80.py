import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (50, 300, "int"),
    "n_pendiente": (10, 80, "int"),
    "n_corta": (10, 60, "int"),
    "k_entrada": (0.5, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_larga, n_pendiente, n_corta, k_entrada, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_larga = close.rolling(n_larga, min_periods=n_larga).mean()
    sma_larga_prev = sma_larga.shift(n_pendiente)
    pendiente_larga = sma_larga - sma_larga_prev

    sma_corta = close.rolling(n_corta, min_periods=n_corta).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_corta, min_periods=n_corta).mean()

    retroceso = sma_corta - k_entrada * atr

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_larga_prev"] = sma_larga_prev
    out["pendiente_larga"] = pendiente_larga
    out["sma_corta"] = sma_corta
    out["atr"] = atr
    out["retroceso_umbral"] = retroceso
    return out


def generate_signals(df, n_larga, n_pendiente, n_corta, k_entrada, hold_max):
    ind = indicators(df, n_larga, n_pendiente, n_corta, k_entrada, hold_max)
    close = df["close"]

    contango_pagado = ind["pendiente_larga"] > 0
    retroceso_ordinario = close < ind["retroceso_umbral"]

    entradas_raw = (contango_pagado & retroceso_ordinario).fillna(False)

    valid = ind["sma_corta"].notna()
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0

    entradas_arr = entradas_raw.to_numpy()
    valid_arr = valid.to_numpy()
    close_arr = close.to_numpy()
    sma_corta_arr = ind["sma_corta"].to_numpy()

    entradas_list = np.zeros(len(df), dtype=bool)
    salidas_list = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_pos:
            if valid_arr[i] and entradas_arr[i]:
                entradas_list[i] = True
                in_pos = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            absorbido = valid_arr[i] and close_arr[i] >= sma_corta_arr[i]
            if absorbido or bars_in_pos >= hold_max:
                salidas_list[i] = True
                in_pos = False
                bars_in_pos = 0

    entradas = pd.Series(entradas_list, index=df.index, dtype=bool)
    salidas = pd.Series(salidas_list, index=df.index, dtype=bool)

    return entradas, salidas