import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),          # ventana de la media/desviación móvil
    "k": (1.0, 3.0, "float"),     # multiplicador de la banda de desviación
    "hold_max": (4, 60, "int"),   # barras máximas en posición (15min c/u)
}


def indicators(df, n, k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(window=n, min_periods=n).mean()
    sd = close.rolling(window=n, min_periods=n).std()

    lower_band = ma - k * sd

    bar_range = high - low
    bar_range_prev = bar_range.shift(1)

    mid_range = low + 0.5 * (high - low)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["bar_range"] = bar_range
    out["bar_range_prev"] = bar_range_prev
    out["mid_range"] = mid_range
    out["hold_max"] = hold_max
    return out


def generate_signals(df, n, k, hold_max):
    ind = indicators(df, n, k, hold_max)

    close = df["close"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    bar_range = ind["bar_range"]
    bar_range_prev = ind["bar_range_prev"]
    mid_range = ind["mid_range"]

    # Condición de entrada (usa solo datos de la barra actual y anteriores):
    # - desplazamiento por debajo de la banda de desviación
    # - agotamiento: el rango de la barra actual es menor que el de la previa
    # - absorción: el cierre queda en la mitad superior del rango de la barra
    raw_entry = (
        (close < lower_band)
        & (bar_range < bar_range_prev)
        & (close >= mid_range)
    ).fillna(False)

    price_exit_cond = (close >= ma).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry.values
    price_exit_vals = price_exit_cond.values

    for i in range(len(df)):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if price_exit_vals[i] or bars_in_pos >= hold_max:
                exits.iat[i] = True
                in_position = False

    return entries, exits