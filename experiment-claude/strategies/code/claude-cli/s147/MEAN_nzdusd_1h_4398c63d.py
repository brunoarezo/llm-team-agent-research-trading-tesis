import pandas as pd
import numpy as np

# Reversión a la media contra banda de desviación en NZDUSD 1h,
# con filtro de rango contenido (evita operar en expansiones de volatilidad).
#
# Tesis: el kiwi es un cruce de liquidez fina fuera de la sesión asiática;
# los desplazamientos bruscos suelen ser ejecución de flujo grande contra un
# libro delgado, que el market maker revierte cobrando spread/prima. Solo se
# opera esa reversión cuando el rango reciente está "contenido" (no en
# expansión), porque una dislocación durante expansión de volatilidad suele
# ser información real y la reversión falla.

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),      # ventana de la media y de su desviación típica
    "k": (1.0, 3.0, "float"),     # nº de desviaciones típicas para la banda inferior
    "atr_n": (5, 50, "int"),      # ventana del rango medio (high-low) reciente
    "hold_max": (5, 100, "int"),  # nº máximo de barras en posición
}


def indicators(df, ma_n, k, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    std = close.rolling(window=ma_n, min_periods=ma_n).std()
    lower_band = ma - k * std

    bar_range = high - low
    mean_range = bar_range.rolling(window=atr_n, min_periods=atr_n).mean()
    # mediana histórica del rango medio sobre las últimas 200 barras (causal,
    # ventana móvil hacia atrás, sin usar datos futuros)
    median_range_200 = mean_range.rolling(window=200, min_periods=atr_n).median()

    out = pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "lower_band": lower_band,
            "mean_range": mean_range,
            "median_range_200": median_range_200,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, k, atr_n, hold_max):
    ind = indicators(df, ma_n, k, atr_n, hold_max)
    close = df["close"]

    dislocated = close < ind["lower_band"]
    contained_range = ind["mean_range"] < ind["median_range_200"]

    raw_entry = (dislocated & contained_range).fillna(False).to_numpy()
    raw_mean_exit = (close >= ind["ma"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if raw_mean_exit[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits