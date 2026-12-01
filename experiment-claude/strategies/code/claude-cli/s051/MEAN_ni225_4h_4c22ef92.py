import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_media": (60, 220, "int"),
    "k_entrada": (1.5, 4.0, "float"),
    "hold_max": (5, 60, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, n_media, k_entrada, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=n_media, min_periods=n_media).mean()
    std = close.rolling(window=n_media, min_periods=n_media).std()
    banda_inferior = sma - k_entrada * std

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["banda_inferior"] = banda_inferior
    out["atr"] = atr
    out["dist_a_banda"] = close - banda_inferior
    return out


def generate_signals(df, n_media, k_entrada, hold_max, stop_atr):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_media, k_entrada, hold_max, stop_atr)
    sma = ind["sma"]
    banda_inferior = ind["banda_inferior"]
    atr = ind["atr"]

    entradas_raw = (close < banda_inferior) & sma.notna() & atr.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    precio_entrada = np.nan

    close_vals = close.values
    sma_vals = sma.values
    atr_vals = atr.values
    entradas_vals = entradas_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_vals[i]:
                en_posicion = True
                barras_en_pos = 0
                precio_entrada = close_vals[i]
                entries_arr[i] = True
        else:
            barras_en_pos += 1
            precio_actual = close_vals[i]
            sma_actual = sma_vals[i]
            atr_actual = atr_vals[i]

            cruce_media = (not math.isnan(sma_actual)) and (precio_actual > sma_actual)
            tiempo_agotado = barras_en_pos >= hold_max
            stop_cola = (not math.isnan(atr_actual)) and (
                precio_actual < precio_entrada - stop_atr * atr_actual
            )

            if cruce_media or tiempo_agotado or stop_cola:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                precio_entrada = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits