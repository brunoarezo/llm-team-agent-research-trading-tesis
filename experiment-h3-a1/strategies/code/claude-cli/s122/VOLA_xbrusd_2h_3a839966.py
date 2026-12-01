import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "dev_mult": (1.0, 4.0, "float"),
    "ratio_max": (0.3, 0.9, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, atr_n, dev_mult, ratio_max, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range y ATR (solo datos pasados y presentes de cada barra)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Media móvil de referencia
    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    # Desviación bajista del cierre respecto a la media, en unidades de ATR
    deviation = (sma - close) / atr

    # Rango de cada barra y su compresión relativa: rango corto (3 barras)
    # frente a rango largo (atr_n barras)
    rng = high - low
    recent_range = rng.rolling(3, min_periods=3).mean()
    long_range = rng.rolling(atr_n, min_periods=atr_n).mean()
    range_ratio = recent_range / long_range

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma": sma,
            "deviation": deviation,
            "range_ratio": range_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, atr_n, dev_mult, ratio_max, hold_max):
    ind = indicators(df, ma_n, atr_n, dev_mult, ratio_max, hold_max)
    close = df["close"]

    # Condiciones de entrada evaluadas sobre la barra ya cerrada
    cond_dev = ind["deviation"] >= dev_mult
    cond_range = ind["range_ratio"] < ratio_max
    raw_entry = (cond_dev & cond_range).fillna(False)

    # Se desplaza una barra: la decisión de entrar en la barra i se basa
    # exclusivamente en información materializada hasta la barra i-1
    # (ya cerrada), nunca en la propia barra i.
    entry_signal = raw_entry.shift(1).fillna(False)

    # Condición de salida por recuperación de la media, también con la
    # barra anterior ya cerrada
    close_above_sma = (close > ind["sma"]).shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = entry_signal.to_numpy()
    exit_cond_vals = close_above_sma.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_cond_vals[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits