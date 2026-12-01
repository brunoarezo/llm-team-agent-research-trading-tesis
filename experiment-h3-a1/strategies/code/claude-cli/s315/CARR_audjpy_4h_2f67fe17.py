import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_largo": (80, 260, "int"),
    "atr_n": (7, 28, "int"),
    "ventana_pullback": (5, 25, "int"),
    "pullback_atr": (0.3, 2.5, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, sma_largo, atr_n, ventana_pullback, pullback_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_larga = close.rolling(sma_largo, min_periods=sma_largo).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    max_ventana = high.rolling(ventana_pullback, min_periods=ventana_pullback).max()
    min_ventana = low.rolling(ventana_pullback, min_periods=ventana_pullback).min()

    retroceso_atr = (max_ventana - close) / atr

    tendencia_alcista = close > sma_larga
    vela_alcista = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["atr"] = atr
    out["max_ventana"] = max_ventana
    out["min_ventana"] = min_ventana
    out["retroceso_atr"] = retroceso_atr
    out["tendencia_alcista"] = tendencia_alcista
    out["vela_alcista"] = vela_alcista

    return out


def generate_signals(df, sma_largo, atr_n, ventana_pullback, pullback_atr, hold_max):
    ind = indicators(df, sma_largo, atr_n, ventana_pullback, pullback_atr, hold_max)
    close = df["close"]

    entradas = (
        ind["tendencia_alcista"]
        & (ind["retroceso_atr"] >= pullback_atr)
        & ind["vela_alcista"]
        & ind["atr"].notna()
        & ind["sma_larga"].notna()
        & ind["max_ventana"].notna()
    )

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    max_referencia = np.nan

    entradas_arr = entradas.to_numpy()
    close_arr = close.to_numpy()
    max_ventana_arr = ind["max_ventana"].to_numpy()
    sma_larga_arr = ind["sma_larga"].to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = False
            if close_arr[i] > max_referencia:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            elif not np.isnan(sma_larga_arr[i]) and close_arr[i] < sma_larga_arr[i]:
                salir = True

            if salir:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                max_referencia = np.nan
                if entradas_arr[i]:
                    en_posicion = True
                    barras_en_posicion = 0
                    max_referencia = max_ventana_arr[i]
        else:
            if entradas_arr[i]:
                en_posicion = True
                barras_en_posicion = 0
                max_referencia = max_ventana_arr[i]

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas