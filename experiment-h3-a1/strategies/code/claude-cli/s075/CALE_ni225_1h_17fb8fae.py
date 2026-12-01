import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barra_sesion": (1, 5, "int"),
    "dia_semana_1": (0, 4, "int"),
    "dia_semana_2": (0, 4, "int"),
    "n_bajo": (3, 20, "int"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, barra_sesion, dia_semana_1, dia_semana_2, n_bajo, hold_bars):
    close = df["close"]
    low = df["low"]

    # Índice de barra dentro de la sesión del día (0 = primera barra de la jornada).
    day_key = pd.Series(df.index.date, index=df.index)
    bar_of_day = day_key.groupby(day_key).cumcount()
    bar_of_day = pd.Series(bar_of_day.values, index=df.index).astype(float)

    # Día de la semana (0=lunes ... 4=viernes), causal por construcción.
    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    # Mínimo móvil causal de las últimas n_bajo barras (incluye la barra actual ya cerrada).
    roll_min_low = low.rolling(window=n_bajo, min_periods=n_bajo).min()

    # Distancia continua del cierre respecto a ese mínimo (positiva = fuera de liquidación).
    dist_to_min = close - roll_min_low

    out = pd.DataFrame(
        {
            "bar_of_day": bar_of_day,
            "dow": dow,
            "roll_min_low": roll_min_low,
            "dist_to_min": dist_to_min,
        },
        index=df.index,
    )
    return out


def generate_signals(df, barra_sesion, dia_semana_1, dia_semana_2, n_bajo, hold_bars):
    ind = indicators(df, barra_sesion, dia_semana_1, dia_semana_2, n_bajo, hold_bars)
    close = df["close"]
    n = len(df)

    bar_of_day = ind["bar_of_day"]
    dow = ind["dow"]
    roll_min_low = ind["roll_min_low"]

    dias_validos = {float(dia_semana_1), float(dia_semana_2)}

    raw_entry_cond = (
        (bar_of_day == float(barra_sesion))
        & dow.isin(dias_validos)
        & (close > roll_min_low)
    )
    raw_entry_cond = raw_entry_cond.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_arr = raw_entry_cond.values
    close_arr = close.values

    # Corte de seguridad fijo (no es un parámetro libre: no cambia el número de
    # disparos programados por calendario, solo acota el riesgo de cola dentro
    # de una operación ya abierta).
    STOP_PCT = 0.02

    in_position = False
    entry_price = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            ret = (close_arr[i] - entry_price) / entry_price
            if bars_since_entry >= hold_bars or ret <= -STOP_PCT:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_since_entry = 0

        if (not in_position) and raw_entry_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_arr[i]
            bars_since_entry = 0

    return entries, exits