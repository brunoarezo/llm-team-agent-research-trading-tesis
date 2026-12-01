import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (100, 300, "int"),
    "ma_corto": (10, 40, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_largo, ma_corto, hold_max):
    close = df["close"]

    sma_largo = close.rolling(window=ma_largo, min_periods=ma_largo).mean()
    sma_corto = close.rolling(window=ma_corto, min_periods=ma_corto).mean()

    down1 = close < close.shift(1)
    down2 = close.shift(1) < close.shift(2)
    down3 = close.shift(2) < close.shift(3)
    tres_bajistas = (down1 & down2 & down3).astype(int)

    estructura_alcista = (close > sma_largo).astype(int)
    bajo_corto = (close < sma_corto).astype(int)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["tres_bajistas"] = tres_bajistas
    out["estructura_alcista"] = estructura_alcista
    out["bajo_corto"] = bajo_corto

    return out


def generate_signals(df, ma_largo, ma_corto, hold_max):
    close = df["close"]

    sma_largo = close.rolling(window=ma_largo, min_periods=ma_largo).mean()
    sma_corto = close.rolling(window=ma_corto, min_periods=ma_corto).mean()

    down1 = close < close.shift(1)
    down2 = close.shift(1) < close.shift(2)
    down3 = close.shift(2) < close.shift(3)
    tres_bajistas = down1 & down2 & down3

    estructura_alcista = close > sma_largo
    bajo_corto = close < sma_corto

    entries = (estructura_alcista & tres_bajistas & bajo_corto).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    cruce_arriba = (close > sma_corto).fillna(False)

    en_posicion = False
    barras_en_pos = 0

    entries_arr = entries.to_numpy()
    cruce_arr = cruce_arriba.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if cruce_arr[i] or barras_en_pos >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits