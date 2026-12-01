import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_centro": (0, 4, "int"),     # día de la semana central (0=lunes ... 4=viernes)
    "ancho": (0, 2, "int"),          # 0 -> 1 día, 1 -> 3 días, 2 -> 5 días alrededor de dia_centro
    "hora_entrada": (8, 20, "int"),  # hora UTC de entrada (tramo previo a la fijación WMR de Londres)
    "ret_win": (3, 15, "int"),       # nº de barras cerradas usadas para el retorno previo
    "hold_bars": (1, 8, "int"),      # nº de barras que se mantiene la posición
}


def _dias_ok(dia_centro, ancho):
    # Conjunto de días de la semana (0=lunes...4=viernes) alrededor de dia_centro
    return {(dia_centro + i) % 5 for i in range(-ancho, ancho + 1)}


def indicators(df, dia_centro, ancho, hora_entrada, ret_win, hold_bars):
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # Retorno acumulado de las ret_win barras YA CERRADAS antes de la barra actual.
    # close.shift(1) es el último cierre disponible antes de la apertura de la barra actual,
    # por lo que no usa información de la barra en curso ni futura.
    close_prev = close.shift(1)
    close_prev_win = close.shift(1 + ret_win)
    ret_prev = (close_prev - close_prev_win) / close_prev_win

    dias_ok = _dias_ok(dia_centro, ancho)
    dia_valido = dow.isin(dias_ok).astype(float)
    hora_valida = (hour == hora_entrada).astype(float)

    out = pd.DataFrame(
        {
            "dow": dow.astype(float),
            "hour": hour.astype(float),
            "ret_prev": ret_prev,
            "dia_valido": dia_valido,
            "hora_valida": hora_valida,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_centro, ancho, hora_entrada, ret_win, hold_bars):
    ind = indicators(df, dia_centro, ancho, hora_entrada, ret_win, hold_bars)

    ret_prev = ind["ret_prev"]
    dia_valido = ind["dia_valido"] > 0.5
    hora_valida = ind["hora_valida"] > 0.5

    condicion_flujo = ret_prev < 0

    entries = dia_valido & hora_valida & condicion_flujo
    entries = entries.fillna(False)

    exits = entries.shift(hold_bars)
    exits = exits.fillna(False).astype(bool)

    entries = entries.astype(bool)

    return entries, exits