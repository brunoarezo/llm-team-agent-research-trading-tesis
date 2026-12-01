import pandas as pd
import numpy as np

# Duración fija (en barras de 30 min) de una sesión completa de contado en
# el Nasdaq (9:30-16:00 ET = 6.5h -> 13 barras de 30 min). Es un hecho de
# calendario, no un dato derivado de precios futuros, así que se fija como
# constante y no como parámetro optimizable.
SESSION_BARS = 13

# Conjuntos de días de la semana candidatos (0=lunes ... 4=viernes).
# dia_set_idx selecciona uno de los tres conjuntos propuestos en la idea.
_DAY_SETS = {
    0: {0},        # lunes
    1: {0, 1},     # lunes, martes
    2: {0, 3},     # lunes, jueves
}

PARAM_SPACE = {
    "dia_set_idx": (0, 2, "int"),        # selector discreto del conjunto de días
    "B_open": (1, 6, "int"),             # nº de barra desde la apertura de sesión
    "H": (1, 6, "int"),                  # barras en posición tras la entrada
    "umbral_prev": (-3.0, 1.0, "float"), # umbral (%) del retorno de la sesión previa
}


def _session_context(df):
    """Devuelve claves y series auxiliares por sesión, todas causales."""
    date_key = df.index.date

    # Nº de barra dentro de la sesión (1 = primera barra tras la apertura).
    # cumcount solo mira barras pasadas de la misma sesión: no hay fuga.
    bar_rank = df.groupby(date_key).cumcount() + 1

    day_of_week = pd.Series(df.index.dayofweek, index=df.index)

    # Retorno (%) de cada sesión ya cerrada: open->close de ESA sesión.
    daily_open = df.groupby(date_key)["open"].first()
    daily_close = df.groupby(date_key)["close"].last()
    daily_ret_pct = (daily_close - daily_open) / daily_open * 100.0

    # Se desplaza UNA sesión hacia adelante (shift positivo, no futuro):
    # a la sesión D se le asigna el retorno de la sesión D-1, que ya
    # terminó por completo antes de que D abra.
    prev_daily_ret_pct = daily_ret_pct.shift(1)

    prev_session_ret_pct = pd.Series(date_key, index=df.index).map(prev_daily_ret_pct)

    return bar_rank, day_of_week, prev_session_ret_pct


def indicators(df, dia_set_idx, B_open, H, umbral_prev):
    bar_rank, day_of_week, prev_session_ret_pct = _session_context(df)

    allowed_days = _DAY_SETS[int(round(dia_set_idx))]
    is_allowed_day = day_of_week.isin(allowed_days).astype(int)

    exit_target_rank = min(int(B_open) + int(H), SESSION_BARS)

    out = pd.DataFrame(index=df.index)
    out["bar_rank"] = bar_rank
    out["day_of_week"] = day_of_week
    out["prev_session_ret_pct"] = prev_session_ret_pct
    out["is_allowed_day"] = is_allowed_day
    out["entry_target_rank"] = int(B_open)
    out["exit_target_rank"] = exit_target_rank

    return out


def generate_signals(df, dia_set_idx, B_open, H, umbral_prev):
    ind = indicators(df, dia_set_idx, B_open, H, umbral_prev)

    # La sesión queda "seleccionada" si el día de la semana pertenece al
    # conjunto elegido y la sesión previa (ya cerrada) cayó por debajo del
    # umbral: flujo de aportación sistemática comprando con más fuerza tras
    # la caída. Ambas condiciones son constantes dentro de cada sesión.
    day_selected = (ind["is_allowed_day"] == 1) & (
        ind["prev_session_ret_pct"] <= umbral_prev
    )

    entries = day_selected & (ind["bar_rank"] == ind["entry_target_rank"])
    exits = day_selected & (ind["bar_rank"] == ind["exit_target_rank"])

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits