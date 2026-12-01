import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),   # 0=lunes ... 4=viernes
    "n_bar_dia": (0, 6, "int"),     # posicion de la barra dentro del dia (0 = primera barra del dia)
    "hold_bars": (1, 10, "int"),    # numero de barras a mantener la posicion
    "dia_salida": (0, 4, "int"),    # dia de la semana cuyo cierre fuerza la salida si llega antes
}


def _bar_in_day(index):
    dates = pd.Series(index.normalize(), index=index)
    return dates.groupby(dates).cumcount()


def indicators(df, dia_entrada, n_bar_dia, hold_bars, dia_salida):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx).astype(float)
    bar_in_day = _bar_in_day(idx).astype(float)

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["bar_in_day"] = bar_in_day
    out["es_dia_entrada"] = (dow == float(dia_entrada)).astype(float)
    out["es_bar_entrada"] = (bar_in_day == float(n_bar_dia)).astype(float)
    out["es_dia_salida"] = (dow == float(dia_salida)).astype(float)
    return out


def generate_signals(df, dia_entrada, n_bar_dia, hold_bars, dia_salida):
    ind = indicators(df, dia_entrada, n_bar_dia, hold_bars, dia_salida)
    n = len(df)

    dow = ind["dow"].to_numpy()
    bar_in_day = ind["bar_in_day"].to_numpy()

    entries_arr = (dow == float(dia_entrada)) & (bar_in_day == float(n_bar_dia))

    exits_arr = np.zeros(n, dtype=bool)
    entry_positions = np.where(entries_arr)[0]

    for i in entry_positions:
        max_exit = min(i + hold_bars, n - 1)
        if max_exit <= i:
            continue

        exit_pos = max_exit
        last_salida = None
        for j in range(i + 1, max_exit + 1):
            if dow[j] == float(dia_salida):
                last_salida = j

        if last_salida is not None:
            exit_pos = last_salida

        exits_arr[exit_pos] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits