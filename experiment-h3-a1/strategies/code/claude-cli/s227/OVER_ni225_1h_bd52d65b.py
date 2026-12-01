import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),             # periodo de la SMA de filtro de tendencia sobre barras cerradas
    "hold_bars": (1, 4, "int"),           # barras de 1h que se mantiene la posicion al inicio de la semana siguiente
    "friday_entry_hour": (0, 23, "int"),  # hora (0-23) del dia que marca la barra de cierre del viernes usada para entrar
}


def indicators(df, ma_n, hold_bars, friday_entry_hour):
    close = df["close"]

    # SMA sobre barras cerradas: usa solo close hasta la barra actual (incluida), nunca futuras.
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    close_minus_sma = close - sma

    dayofweek = pd.Series(df.index.dayofweek, index=df.index).astype(float)  # Lunes=0 ... Viernes=4
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    # Marca causal (no requiere conocer barras futuras): la barra de la hora de cierre
    # asignada al viernes. Al ser una hora de reloj fija de la sesion, es informacion
    # disponible de antemano y no un dato futuro del precio.
    is_friday_entry_hour = ((dayofweek == 4) & (hour == float(friday_entry_hour))).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "close_minus_sma": close_minus_sma,
            "dayofweek": dayofweek,
            "hour": hour,
            "is_friday_entry_hour": is_friday_entry_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, hold_bars, friday_entry_hour):
    ind = indicators(df, ma_n, hold_bars, friday_entry_hour)

    above_sma = df["close"] > ind["sma"]
    is_entry_bar = ind["is_friday_entry_hour"] > 0.5

    entries = (above_sma & is_entry_bar).fillna(False).astype(bool)

    # Salida incondicional 'hold_bars' barras despues de la entrada. shift(n) con n>0
    # solo mira hacia atras (que barra, hold_bars posiciones antes, fue entrada),
    # nunca hacia adelante: es la forma causal de expresar un cierre por tiempo.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits