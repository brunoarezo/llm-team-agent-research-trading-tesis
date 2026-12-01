import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 20, "int"),
    "hold_bars": (2, 8, "int"),
    "atr_n": (5, 30, "int"),
    "rango_mult": (0.5, 1.5, "float"),
    "sma_n": (10, 60, "int"),
}


def indicators(df, hora_entrada, hold_bars, atr_n, rango_mult, sma_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    atr_median = atr.rolling(100).median()
    sma = close.rolling(sma_n).mean()
    min3 = low.rolling(3).min().shift(1)

    hour = df.index.hour
    es_hora_entrada = pd.Series(hour == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["sma"] = sma
    out["min3_prev"] = min3
    out["es_hora_entrada"] = es_hora_entrada
    return out


def generate_signals(df, hora_entrada, hold_bars, atr_n, rango_mult, sma_n):
    ind = indicators(df, hora_entrada, hold_bars, atr_n, rango_mult, sma_n)
    close = df["close"]

    rango_contenido = ind["atr"] < (rango_mult * ind["atr_median"])
    sobre_media = close > ind["sma"]

    entries = ind["es_hora_entrada"] & rango_contenido & sobre_media
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        stop_level = ind["min3_prev"].iloc[i]
        if pd.isna(stop_level):
            continue

        salida_tiempo = i + hold_bars
        limite = min(salida_tiempo, n - 1)

        salida_idx = None
        for j in range(i + 1, limite + 1):
            if close.iloc[j] < stop_level:
                salida_idx = j
                break

        if salida_idx is None:
            salida_idx = limite

        exits.iloc[salida_idx] = True

    return entries, exits