import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_cierre_debil": (0.10, 0.50, "float"),
    "actividad_min": (1.0, 3.0, "float"),
    "ventana_n": (5, 30, "int"),
    "hold_bars": (1, 5, "int"),
}

EPS = 1e-9


def indicators(df, umbral_cierre_debil, actividad_min, ventana_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # La hora de cierre regular es un dato de calendario (conocido de antemano,
    # no proviene de los precios), por eso puede obtenerse de la hora máxima
    # presente en el índice sin introducir información futura de precio.
    closing_hour = int(pd.Series(df.index.hour).max())
    is_close_bar = df.index.hour == closing_hour

    # Debilidad del cierre DENTRO de la propia barra de cierre (sin mirar
    # nada posterior a ella).
    weak_close = (close - low) / (high - low + EPS)
    bar_range = high - low

    # Serie de "una observación por día" formada solo por las barras de
    # cierre, en orden cronológico.
    session_close_price = close[is_close_bar]
    session_range = bar_range[is_close_bar]

    # Retorno de la sesión completa del DÍA PREVIO: usa shift(1) y shift(2)
    # sobre la serie diaria, es decir, cierre de ayer vs cierre de antes de
    # ayer. En la propia barra de cierre de HOY esto ya es información
    # enteramente pasada.
    prev_close_1 = session_close_price.shift(1)
    prev_close_2 = session_close_price.shift(2)
    prev_day_return_sessions = prev_close_1 / (prev_close_2 + EPS) - 1.0

    # Rango medio de las últimas N barras de cierre, excluyendo la barra de
    # cierre actual (shift(1) antes del rolling).
    avg_range_sessions = (
        session_range.shift(1).rolling(ventana_n, min_periods=ventana_n).mean()
    )

    # Se reexpande a la frecuencia intradía con forward-fill: el valor queda
    # disponible exactamente en el instante de la barra de cierre que lo
    # genera y se mantiene constante hasta la siguiente barra de cierre.
    # ffill nunca trae información de instantes futuros.
    prev_day_return = prev_day_return_sessions.reindex(df.index, method="ffill")
    avg_close_range = avg_range_sessions.reindex(df.index, method="ffill")

    activity_ratio = bar_range / (avg_close_range + EPS)

    out = pd.DataFrame(index=df.index)
    out["weak_close"] = weak_close
    out["bar_range"] = bar_range
    out["prev_day_return"] = prev_day_return
    out["avg_close_range"] = avg_close_range
    out["activity_ratio"] = activity_ratio
    out["is_close_bar"] = is_close_bar.astype(float)
    return out


def generate_signals(df, umbral_cierre_debil, actividad_min, ventana_n, hold_bars):
    ind = indicators(df, umbral_cierre_debil, actividad_min, ventana_n, hold_bars)

    is_close_bar = ind["is_close_bar"] > 0.5
    weak_cond = ind["weak_close"] < umbral_cierre_debil
    prev_day_cond = ind["prev_day_return"] < 0.0
    activity_cond = ind["activity_ratio"] > actividad_min

    entries = (is_close_bar & weak_cond & prev_day_cond & activity_cond).fillna(False)

    # Salida en la primera barra de la sesión siguiente; hold_bars actúa
    # como el número de barras tras la entrada en que se fuerza la salida
    # (con hold_bars = 1 coincide con "la primera barra de la sesión
    # siguiente" en datos intradía sin huecos dentro de la sesión).
    exits = entries.shift(hold_bars).fillna(False)

    return entries, exits