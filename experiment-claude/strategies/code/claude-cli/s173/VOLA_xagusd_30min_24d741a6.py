import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_compresion": (5, 40, "int"),
    "k_comp": (0.2, 1.0, "float"),
    "k_tics": (1.0, 4.0, "float"),
    "n_salida": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_compresion, k_comp, k_tics, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango de compresión: se calcula sobre las n_compresion barras PREVIAS
    # a la actual (excluyendo la barra en curso mediante shift(1)).
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    prev_high_max = prev_high.rolling(window=n_compresion, min_periods=n_compresion).max()
    prev_low_min = prev_low.rolling(window=n_compresion, min_periods=n_compresion).min()
    rango_n = prev_high_max - prev_low_min

    # Mediana histórica del rango (últimas 200 barras, solo con datos ya
    # conocidos hasta la barra actual inclusive; rango_n en t ya excluye t).
    mediana_200 = rango_n.rolling(window=200, min_periods=50).median()

    ratio_comp = rango_n / mediana_200
    is_compressed = rango_n <= (k_comp * mediana_200)

    # Expansión de tics: volumen actual vs mediana de volumen de las 50
    # barras previas (excluyendo la actual).
    vol_median50 = volume.shift(1).rolling(window=50, min_periods=25).median()
    vol_ratio = volume / vol_median50

    # Media móvil de salida sobre el close (incluye la barra actual, dato ya
    # conocido al cierre de la barra).
    sma_salida = close.rolling(window=n_salida, min_periods=n_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_n"] = rango_n
    out["mediana_200"] = mediana_200
    out["ratio_comp"] = ratio_comp
    out["prev_high_max"] = prev_high_max
    out["vol_median50"] = vol_median50
    out["vol_ratio"] = vol_ratio
    out["sma_salida"] = sma_salida
    out["is_compressed"] = is_compressed.astype(float)

    return out


def generate_signals(df, n_compresion, k_comp, k_tics, n_salida, hold_max):
    ind = indicators(df, n_compresion, k_comp, k_tics, n_salida, hold_max)
    close = df["close"]

    breakout = close > ind["prev_high_max"]
    compressed = ind["is_compressed"] > 0.5
    tick_expansion = ind["vol_ratio"] >= k_tics

    entries_raw = (breakout & compressed & tick_expansion).fillna(False)
    sma_exit = ind["sma_salida"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma_exit.to_numpy()
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            sma_val = sma_arr[i]
            cond_sma = (not math.isnan(sma_val)) and (close_arr[i] < sma_val)
            cond_hold = bars_held >= hold_max
            if cond_sma or cond_hold:
                exits_out[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits