import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),      # ventana de la media que define tendencia y banda
    "pend_n": (3, 20, "int"),     # barras atrás para medir la pendiente de la media
    "k": (0.5, 2.5, "float"),     # ancho de la banda inferior en desviaciones estándar
    "hold_max": (5, 60, "int"),   # máximo de barras en posición antes de salir por tiempo
}


def indicators(df, n_ma, pend_n, k, hold_max):
    close = df["close"]

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    std = close.rolling(window=n_ma, min_periods=n_ma).std()
    slope = ma - ma.shift(pend_n)
    lower_band = ma - k * std

    return pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "slope": slope,
            "lower_band": lower_band,
        },
        index=df.index,
    )


def generate_signals(df, n_ma, pend_n, k, hold_max):
    ind = indicators(df, n_ma, pend_n, k, hold_max)

    close = df["close"].values
    ma = ind["ma"].values
    slope = ind["slope"].values
    lower_band = ind["lower_band"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if np.isnan(ma[i]) or np.isnan(slope[i]) or np.isnan(lower_band[i]):
            continue

        if not in_position:
            if slope[i] > 0 and close[i] < lower_band[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if close[i] > ma[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )