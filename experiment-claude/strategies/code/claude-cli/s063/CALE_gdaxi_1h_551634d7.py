import pandas as pd
import numpy as np

PARAM_SPACE = {
    "filtro_tendencia": (5, 30, "int"),   # nº de barras de la media móvil de tendencia
    "hora_cierre": (14, 20, "int"),       # hora (CET) del cierre de la sesión de contado -> entrada
    "hora_apertura": (7, 11, "int"),      # hora (CET) de la reapertura -> salida
    "hold_max": (8, 30, "int"),           # nº máximo de barras en posición si no aparece hora_apertura
}


def indicators(df, filtro_tendencia, hora_cierre, hora_apertura, hold_max):
    close = df["close"]
    sma = close.rolling(window=filtro_tendencia, min_periods=filtro_tendencia).mean()
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma
    out["dist_close_sma"] = close - sma
    out["hour"] = hour
    out["is_close_hour"] = (hour == hora_cierre).astype(int)
    out["is_open_hour"] = (hour == hora_apertura).astype(int)
    return out


def generate_signals(df, filtro_tendencia, hora_cierre, hora_apertura, hold_max):
    close = df["close"]
    sma = close.rolling(window=filtro_tendencia, min_periods=filtro_tendencia).mean()

    hours = df.index.hour  # numpy ndarray de enteros, ya calculado a partir del índice
    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        h = hours[i]

        if in_position:
            bars_held += 1
            if h == hora_apertura or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
                continue  # no reabrir en la misma barra en que se cierra

        if not in_position:
            if h == hora_cierre and not np.isnan(sma_vals[i]) and close_vals[i] > sma_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s