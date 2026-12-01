import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),   # hora del día (índice de la barra 1h) en la que se evalúa la entrada
    "dias_activos": (0, 4, "int"),    # selector de subconjunto fijo de días de la semana activos
    "n_prev": (1, 10, "int"),         # nº de barras cerradas previas usadas para medir el retorno reciente
    "hold_horas": (1, 12, "int"),     # horizonte de mantenimiento en horas dentro del mismo día
}

# Subconjuntos fijos de días de la semana (0=lunes ... 4=viernes) entre los que
# selecciona el parámetro entero dias_activos.
_DIAS_SUBSETS = [
    (0, 1),          # lunes-martes
    (0, 1, 2),       # lunes-miércoles
    (0, 1, 2, 3),    # lunes-jueves
    (0, 1, 2, 3, 4), # toda la semana
    (1, 2, 3),       # martes-jueves
]


def indicators(df, hora_entrada, dias_activos, n_prev, hold_horas):
    close = df["close"]

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Retorno de las n_prev barras cerradas ANTERIORES a la barra actual:
    # usa close.shift(1) (última barra cerrada) contra close.shift(1+n_prev),
    # nunca la barra actual ni datos futuros.
    ret_prev = close.shift(1).pct_change(n_prev)

    out = pd.DataFrame(
        {
            "hour": hour,
            "dow": dow,
            "ret_prev": ret_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, dias_activos, n_prev, hold_horas):
    ind = indicators(df, hora_entrada, dias_activos, n_prev, hold_horas)

    idx = int(dias_activos) % len(_DIAS_SUBSETS)
    dias_activos_set = set(_DIAS_SUBSETS[idx])

    hour = ind["hour"]
    dow = ind["dow"]
    ret_prev = ind["ret_prev"]

    entries = (hour == hora_entrada) & dow.isin(dias_activos_set) & (ret_prev < 0)
    entries = entries.fillna(False)

    # Mapa día_calendario -> lista ordenada de timestamps de ese día (basado
    # únicamente en la estructura temporal del índice, no en precios futuros).
    day_of = df.index.normalize()
    day_to_ts = {}
    for ts, d in zip(df.index, day_of):
        day_to_ts.setdefault(d, []).append(ts)

    target_hour = hora_entrada + hold_horas

    exits = pd.Series(False, index=df.index)
    entry_timestamps = df.index[entries]

    for ts in entry_timestamps:
        d = ts.normalize()
        day_list = day_to_ts[d]
        exit_ts = None
        for cand in day_list:
            if cand.hour == target_hour:
                exit_ts = cand
                break
        if exit_ts is None:
            exit_ts = day_list[-1]
        exits.loc[exit_ts] = True

    return entries, exits