import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 30, "int"),
    "n_lenta": (20, 80, "int"),
    "n_pendiente": (5, 30, "int"),
    "hold_bars": (10, 100, "int"),
}


def indicators(df, n_rapida, n_lenta, n_pendiente, hold_bars):
    close = df["close"]

    ma_rapida = close.rolling(window=n_rapida, min_periods=n_rapida).mean()
    ma_lenta = close.rolling(window=n_lenta, min_periods=n_lenta).mean()
    # Pendiente de la media lenta: variación respecto a n_pendiente barras atrás.
    # Solo usa datos ya conocidos (shift positivo, hacia el pasado).
    pendiente_lenta = ma_lenta - ma_lenta.shift(n_pendiente)

    out = pd.DataFrame(
        {
            "ma_rapida": ma_rapida,
            "ma_lenta": ma_lenta,
            "pendiente_lenta": pendiente_lenta,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rapida, n_lenta, n_pendiente, hold_bars):
    ind = indicators(df, n_rapida, n_lenta, n_pendiente, hold_bars)
    ma_rapida = ind["ma_rapida"]
    ma_lenta = ind["ma_lenta"]
    pendiente_lenta = ind["pendiente_lenta"]
    close = df["close"]

    # Condición de entrada: tendencia alcista confirmada por cruce, precio por
    # encima de la media rápida y pendiente de la media lenta persistentemente
    # positiva. NaN en los primeros tramos (rolling/shift) se evalúan como False.
    cond_entry = (ma_rapida > ma_lenta) & (close > ma_rapida) & (pendiente_lenta > 0)
    cond_entry = cond_entry.fillna(False)

    # Condición de salida por cruce bajista de las medias.
    cond_cross_down = (ma_rapida < ma_lenta).fillna(False)

    n = len(df)
    entry_arr = cond_entry.to_numpy()
    cross_down_arr = cond_cross_down.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            # Salida por cruce bajista o por tiempo (hold_bars barras), lo que
            # ocurra primero. Tras la salida, si las condiciones de entrada
            # siguen dándose en barras posteriores, se permite reentrada
            # inmediata (se evalúa de forma natural en las siguientes barras).
            if cross_down_arr[i] or bars_since_entry >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits