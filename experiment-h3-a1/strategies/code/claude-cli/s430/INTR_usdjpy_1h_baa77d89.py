import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "dip_len": (5, 60, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, entry_hour, dip_len, hold_bars):
    close = df["close"]

    # Hora de la barra (asumiendo índice en la zona horaria del feed, p.ej. JST)
    bar_hour = pd.Series(df.index.hour, index=df.index)

    # Día hábil: lunes(0) a viernes(4)
    is_weekday = pd.Series(df.index.weekday < 5, index=df.index)

    # Máximo de los dip_len cierres PREVIOS a la barra actual (sin incluirla),
    # para no usar información de la propia barra de entrada como referencia.
    prior_max = close.shift(1).rolling(window=dip_len, min_periods=dip_len).max()

    is_dip = close < prior_max

    is_entry_hour = bar_hour == entry_hour

    out = pd.DataFrame(index=df.index)
    out["bar_hour"] = bar_hour.astype(float)
    out["is_weekday"] = is_weekday.astype(float)
    out["prior_max"] = prior_max
    out["is_dip"] = is_dip.astype(float)
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["hold_bars"] = float(hold_bars)

    return out


def generate_signals(df, entry_hour, dip_len, hold_bars):
    ind = indicators(df, entry_hour, dip_len, hold_bars)

    raw_entry = (
        (ind["is_weekday"] > 0.5)
        & (ind["is_entry_hour"] > 0.5)
        & (ind["is_dip"] > 0.5)
    )
    raw_entry = raw_entry.fillna(False)

    # Una sola posición a la vez: no se abre una nueva entrada si ya hay
    # una posición abierta esperando su salida por tiempo.
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    raw_entry_arr = raw_entry.to_numpy()
    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if bars_since_entry >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
        elif raw_entry_arr[i]:
            entries_arr[i] = True
            in_position = True
            bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits