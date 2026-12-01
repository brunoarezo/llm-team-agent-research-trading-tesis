import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_viernes": (2, 11, "int"),   # posición ordinal de la barra dentro del día del viernes (0 = primera barra del día)
    "ultimas_n": (2, 12, "int"),      # nº de barras cerradas usadas para medir el retorno previo al cierre de libros
    "hold_bars": (1, 8, "int"),       # nº de barras mantenidas tras la reapertura del lunes
}


def indicators(df, hora_viernes, ultimas_n, hold_bars):
    """
    Devuelve los valores continuos intermedios:
      - day_bar_pos: posición ordinal (0,1,2,...) de la barra dentro de su día de calendario.
        Se calcula con cumcount() sobre grupos por fecha, que solo cuenta apariciones ya vistas
        (causal, no usa información futura).
      - momentum_prev: retorno de las últimas `ultimas_n` barras cerradas (pct_change causal).
      - is_target_friday_bar: 1 si la barra es la barra nº `hora_viernes` de un viernes.
      - is_monday_first: 1 si la barra es la primera barra de un lunes (reapertura tras el fin de semana).
    """
    dow = df.index.dayofweek

    day_bar_pos = df.groupby(df.index.normalize()).cumcount()

    momentum_prev = df["close"].pct_change(ultimas_n)

    is_target_friday_bar = ((dow == 4) & (day_bar_pos.values == hora_viernes)).astype(int)
    is_monday_first = ((dow == 0) & (day_bar_pos.values == 0)).astype(int)

    out = pd.DataFrame(index=df.index)
    out["day_bar_pos"] = day_bar_pos.values
    out["momentum_prev"] = momentum_prev
    out["is_target_friday_bar"] = is_target_friday_bar
    out["is_monday_first"] = is_monday_first
    return out


def generate_signals(df, hora_viernes, ultimas_n, hold_bars):
    """
    Entrada: al cierre de la barra nº `hora_viernes` del viernes, solo si el retorno de las
             últimas `ultimas_n` barras cerradas es negativo (se compra la liquidación de fin
             de semana, no el impulso).
    Salida:  en la barra nº `hold_bars` (contando la reapertura del lunes como barra 1), o en
             la última barra del lunes si `hold_bars` excede la sesión de ese día.
    """
    ind = indicators(df, hora_viernes, ultimas_n, hold_bars)
    n = len(df)

    dow = df.index.dayofweek.values
    dates = df.index.normalize().values

    friday_bar = ind["is_target_friday_bar"].values.astype(bool)
    momentum = ind["momentum_prev"].values
    monday_first = ind["is_monday_first"].values.astype(bool)

    entries_raw = friday_bar & (momentum < 0)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    monday_positions = np.flatnonzero(monday_first)
    entry_positions = np.flatnonzero(entries_raw)

    for pos in entry_positions:
        later_mondays = monday_positions[monday_positions > pos]
        if len(later_mondays) == 0:
            continue
        m_pos = later_mondays[0]
        monday_date = dates[m_pos]

        # última barra del lunes: se avanza mientras la fecha siga siendo ese mismo lunes
        end_of_monday = m_pos
        j = m_pos
        while j < n and dow[j] == 0 and dates[j] == monday_date:
            end_of_monday = j
            j += 1

        exit_pos = min(m_pos + hold_bars - 1, end_of_monday)

        entries.iloc[pos] = True
        exits.iloc[exit_pos] = True

    return entries, exits