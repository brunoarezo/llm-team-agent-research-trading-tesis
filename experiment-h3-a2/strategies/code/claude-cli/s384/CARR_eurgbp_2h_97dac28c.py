import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_corto": (5, 30, "int"),
    "ma_largo": (40, 150, "int"),
    "lookback": (3, 20, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, ma_corto, ma_largo, lookback, hold_bars):
    close = df["close"]
    low = df["low"]

    sma_corto = close.rolling(ma_corto).mean()
    sma_largo = close.rolling(ma_largo).mean()

    min_low_prev = low.shift(1).rolling(lookback).min()

    tendencia_alcista = (close > sma_largo) & (sma_corto > sma_largo)
    retroceso = (close < sma_corto) & (close > min_low_prev)

    out = pd.DataFrame(index=df.index)
    out["sma_corto"] = sma_corto
    out["sma_largo"] = sma_largo
    out["min_low_prev"] = min_low_prev
    out["tendencia_alcista"] = tendencia_alcista
    out["retroceso"] = retroceso
    return out


def generate_signals(df, ma_corto, ma_largo, lookback, hold_bars):
    ind = indicators(df, ma_corto, ma_largo, lookback, hold_bars)

    close = df["close"]
    sma_corto = ind["sma_corto"]
    sma_largo = ind["sma_largo"]

    entries = ind["tendencia_alcista"] & ind["retroceso"]
    entries = entries.fillna(False)

    recupera_media_corta = close > sma_corto
    emergencia = close < sma_largo

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    recupera_arr = recupera_media_corta.fillna(False).to_numpy()
    emergencia_arr = emergencia.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            salida_normal = recupera_arr[i]
            salida_tiempo = bars_in_trade >= hold_bars
            salida_emergencia = emergencia_arr[i]
            if salida_normal or salida_tiempo or salida_emergencia:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits