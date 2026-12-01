import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (13, 19, "int"),
    "ret_semana_min": (0.01, 0.08, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_cierre, ret_semana_min, hold_bars):
    idx = df.index
    dayofweek = idx.dayofweek
    hour = idx.hour

    # Barra de cierre semanal: viernes a la hora "hora_cierre". Se define
    # solo con la marca de tiempo de la propia barra (dia y hora conocidos
    # en el instante en que esa barra cierra), sin mirar barras futuras.
    is_friday_close = pd.Series((dayofweek == 4) & (hour == hora_cierre), index=idx)

    # Close solo en las barras de cierre de viernes, resto NaN.
    friday_close_raw = df["close"].where(is_friday_close)

    # Forward-fill: en cada instante lleva el ultimo close de viernes ya
    # observado (nunca uno futuro). En la propia barra del cierre de viernes
    # el valor se actualiza justo ahi.
    friday_close_ffill = friday_close_raw.ffill()

    # Close del viernes de la semana ANTERIOR visto desde la barra actual:
    # se toma el valor tal como estaba en la barra inmediatamente anterior
    # (shift hacia atras, backward-looking), que todavia conserva el close
    # de la semana previa porque la actualizacion de esta semana ocurre
    # exactamente en la barra de cierre actual, no antes.
    prev_friday_close = friday_close_ffill.shift(1)

    # Retorno semanal: close de la barra de cierre de viernes actual frente
    # al close del viernes anterior, ambos ya conocidos en el momento de la
    # propia barra (el close actual es el precio de la barra que se esta
    # evaluando, no uno futuro).
    weekly_return = df["close"] / prev_friday_close - 1.0

    # Posicion de la barra dentro de su sesion diaria, contando solo con
    # barras pasadas/presentes del mismo dia (cumcount es causal: en cada
    # fila solo sabe cuantas barras de ese dia ya han pasado, incluida ella).
    day_id = idx.normalize()
    bar_pos_in_day = df.groupby(day_id).cumcount() + 1

    is_monday = pd.Series(dayofweek == 0, index=idx)

    out = pd.DataFrame(index=idx)
    out["is_friday_close"] = is_friday_close
    out["prev_friday_close"] = prev_friday_close
    out["weekly_return"] = weekly_return
    out["is_monday"] = is_monday
    out["bar_pos_in_day"] = bar_pos_in_day
    return out


def generate_signals(df, hora_cierre, ret_semana_min, hold_bars):
    ind = indicators(df, hora_cierre, ret_semana_min, hold_bars)

    # Entrada: cierre del viernes, salvo que la semana haya sido de estres
    # (retorno semanal por debajo de -ret_semana_min). Sin mas filtros.
    entries = ind["is_friday_close"] & (ind["weekly_return"] >= -ret_semana_min)
    entries = entries.fillna(False).astype(bool)

    # Salida: cierre de la barra numero hold_bars desde la reapertura del
    # lunes (primera barra de la sesion del lunes si hold_bars=1).
    exits = ind["is_monday"] & (ind["bar_pos_in_day"] == hold_bars)
    exits = exits.fillna(False).astype(bool)

    return entries, exits