import pandas as pd
import numpy as np

# Prima de calendario por día de la semana en el crudo WTI:
# compra del cierre de la jornada de recomposición de cobertura de productores.
#
# Tesis: el flujo de cobertura semanal de productores/refinadores se concentra
# en un día fijo de la semana (p. ej. entorno al informe de inventarios de
# EE.UU.), generando presión vendedora sistemática que se descarga ese día y
# luego revierte porque es flujo de cobertura, no información nueva. Se compra
# el cierre de ese día cuando el retorno acumulado intradía ha sido débil o
# plano (confirmando descarga de cobertura, no impulso alcista), y se sale al
# cierre del día hábil siguiente o antes si pasan hold_bars barras de 1h.

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),      # 0=lunes ... 4=viernes: día de la semana que dispara la entrada
    "ret_max": (-0.02, 0.02, "float"),  # retorno intradía máximo (desde apertura del día) para considerar "débil/plano"
    "hold_bars": (4, 48, "int"),     # nº máximo de barras de 1h que se mantiene la posición
}


def indicators(df, entry_dow, ret_max, hold_bars):
    day_key = pd.Series(df.index.date, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    # apertura de la primera barra de cada día calendario (solo usa barras
    # pasadas/propias del mismo día, nunca información futura)
    day_first_open = df.groupby(day_key)["open"].transform("first")
    day_cum_ret = (df["close"] / day_first_open) - 1.0

    # posición de la barra dentro del día y tamaño del día (estructura de
    # calendario conocida de antemano, no precio futuro)
    day_size = day_key.groupby(day_key).transform("size")
    day_pos = day_key.groupby(day_key).cumcount() + 1
    is_last_bar_of_day = (day_pos == day_size).astype(float)

    out = pd.DataFrame(
        {
            "dow": dow,
            "day_cum_ret": day_cum_ret,
            "is_last_bar_of_day": is_last_bar_of_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_dow, ret_max, hold_bars):
    ind = indicators(df, entry_dow, ret_max, hold_bars)
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    if n == 0:
        return entries, exits

    dow_vals = ind["dow"].values
    day_cum_ret_vals = ind["day_cum_ret"].values
    is_last_vals = ind["is_last_bar_of_day"].values > 0.5

    raw_entry = (dow_vals == float(entry_dow)) & is_last_vals & (day_cum_ret_vals < ret_max)
    raw_entry = np.where(np.isnan(day_cum_ret_vals), False, raw_entry)

    day_key = np.array(df.index.date)
    unique_days = sorted(set(day_key.tolist()))
    day_rank = {d: i for i, d in enumerate(unique_days)}

    # última posición (barra) observada para cada día calendario
    last_pos_of_day = {}
    for pos in range(n):
        last_pos_of_day[day_key[pos]] = pos

    entry_positions = np.where(raw_entry)[0]

    for p in entry_positions:
        entries.iloc[p] = True
        d = day_key[p]
        rank = day_rank[d]

        exit_pos_hold = min(p + int(hold_bars), n - 1)

        exit_pos_calendar = None
        if rank + 1 < len(unique_days):
            next_day = unique_days[rank + 1]
            exit_pos_calendar = last_pos_of_day.get(next_day, None)

        if exit_pos_calendar is not None:
            exit_pos = min(exit_pos_hold, exit_pos_calendar)
        else:
            exit_pos = exit_pos_hold

        if exit_pos <= p:
            exit_pos = min(p + 1, n - 1)

        exits.iloc[exit_pos] = True

    return entries, exits