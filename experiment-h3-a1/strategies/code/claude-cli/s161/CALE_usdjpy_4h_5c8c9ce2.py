import pandas as pd
import numpy as np
import math

# Día de la semana objetivo para el disparo de entrada (lunes = 0).
# No es un parámetro libre: es una constante estructural de la idea
# ("principio de semana"), no algo que deba optimizarse.
DOW_ENTRY = 0  # 0=lunes, 1=martes, ..., 4=viernes

PARAM_SPACE = {
    "ret_win": (1, 10, "int"),     # nº de barras 4h (cerradas) para medir el retorno previo al cierre del viernes
    "ma_len": (10, 80, "int"),     # longitud de la media móvil de tendencia
    "hold_bars": (4, 24, "int"),   # nº de barras 4h que se mantiene la posición tras la entrada
}


def indicators(df, ret_win, ma_len, hold_bars):
    close = df["close"]

    # Día de la semana de cada barra (0=lunes ... 4=viernes).
    dow = pd.Series(close.index.dayofweek, index=df.index)

    # Marca la PRIMERA barra 4h que cierra ya dentro del día objetivo
    # (transición desde un día distinto al día objetivo -> día objetivo).
    is_target_dow = dow == DOW_ENTRY
    prev_is_target_dow = is_target_dow.shift(1).fillna(False).astype(bool)
    is_first_bar_target_dow = (is_target_dow & (~prev_is_target_dow)).astype(float)

    # Cierre de la última barra ya cerrada antes de la actual (evita mirar
    # la barra en curso). Para la primera barra del lunes, esto coincide
    # con el cierre de la última barra 4h del viernes previo.
    prev_close = close.shift(1)

    # Retorno de las ret_win barras cerradas previas, medido hasta ese
    # cierre de referencia (cierre del viernes en la barra de entrada).
    ref_close = prev_close.shift(ret_win)
    weekly_ret_prev_close = prev_close / ref_close - 1.0

    # Media móvil de tendencia sobre cierres ya cerrados (incluye la barra
    # actual, que ya cerró en el momento de evaluar la señal).
    ma = close.rolling(ma_len, min_periods=ma_len).mean()
    close_vs_ma = close - ma

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow.astype(float)
    out["is_first_bar_target_dow"] = is_first_bar_target_dow
    out["weekly_ret_prev_close"] = weekly_ret_prev_close
    out["ma"] = ma
    out["close_vs_ma"] = close_vs_ma
    return out


def generate_signals(df, ret_win, ma_len, hold_bars):
    ind = indicators(df, ret_win, ma_len, hold_bars)
    close = df["close"]

    is_first_bar = ind["is_first_bar_target_dow"].astype(bool)
    weak_prev_close = ind["weekly_ret_prev_close"] < 0.0   # cierre semanal previo débil (yen fuerte)
    above_ma = close > ind["ma"]                            # filtro de tendencia estructural

    entries = (is_first_bar & weak_prev_close & above_ma).fillna(False)

    # Salida: hold_bars barras 4h después de cada entrada (tramo fijo de
    # lunes a mitad de semana), sin condición discrecional adicional.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits