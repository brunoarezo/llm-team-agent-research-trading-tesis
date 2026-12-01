import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),     # dia de la semana de disparo: 0=lunes ... 4=viernes (martes=1 por defecto)
    "entry_hour": (0, 23, "int"),   # hora (0-23) de la barra ya cerrada que dispara la entrada
    "hold_bars": (2, 60, "int"),    # barras de 1h que se mantiene la posicion tras la entrada
    "low_n": (5, 60, "int"),        # barras previas a la entrada usadas para el suelo de control de perdida
}


def indicators(df, entry_dow, entry_hour, hold_bars, low_n):
    idx = df.index
    dow = pd.Series(idx.dayofweek.astype(float), index=idx)
    hour = pd.Series(idx.hour.astype(float), index=idx)

    # Corte de calendario puramente sobre barras ya cerradas (sin usar la barra actual como futuro)
    is_trigger = ((dow == float(entry_dow)) & (hour == float(entry_hour))).astype(float)

    # Suelo de control de perdida: minimo de las low_n barras ANTERIORES a la barra actual
    rolling_low = df["low"].shift(1).rolling(window=low_n, min_periods=low_n).min()

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour
    out["is_trigger"] = is_trigger
    out["rolling_low_prev"] = rolling_low
    return out


def generate_signals(df, entry_dow, entry_hour, hold_bars, low_n):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    trigger = (dow == entry_dow) & (hour == entry_hour)

    # Minimo de las low_n barras previas a la barra actual, sin incluir la barra actual
    rolling_low = df["low"].shift(1).rolling(window=low_n, min_periods=low_n).min()

    close = df["close"].values
    trigger_vals = trigger
    rolling_low_vals = rolling_low.values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if (close[i] < stop_level) or (bars_in_trade >= hold_bars):
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                stop_level = -np.inf
            continue

        if trigger_vals[i] and not np.isnan(rolling_low_vals[i]):
            entries[i] = True
            in_position = True
            bars_in_trade = 0
            stop_level = rolling_low_vals[i]

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits