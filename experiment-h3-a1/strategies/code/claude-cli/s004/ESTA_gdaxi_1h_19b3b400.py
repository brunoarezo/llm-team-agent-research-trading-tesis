import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (7, 11, "int"),    # hora local de apertura del contado alemán (centro ~9)
    "hora_cierre": (14, 19, "int"),     # hora local de la última barra de la sesión diurna (centro ~17)
    "loc_max": (0.1, 0.6, "float"),     # umbral de posición del cierre dentro del rango diario
}


def _session_range(df, hora_apertura):
    """Máximo y mínimo acumulados de la sesión diurna, sin mirar el futuro.

    Para cada barra desde la apertura del contado, calcula el máximo/mínimo
    corrido dentro del día (reinicia cada jornada), usando solo información
    disponible hasta esa barra.
    """
    hour = df.index.hour
    day = df.index.normalize()

    masked_high = df["high"].where(hour >= hora_apertura)
    masked_low = df["low"].where(hour >= hora_apertura)

    sess_high = masked_high.groupby(day).cummax()
    sess_low = masked_low.groupby(day).cummin()

    return sess_high, sess_low


def indicators(df, hora_apertura, hora_cierre, loc_max):
    hour = df.index.hour

    sess_high, sess_low = _session_range(df, hora_apertura)
    rango = sess_high - sess_low

    loc = (df["close"] - sess_low) / rango
    loc = loc.where(rango > 0)  # evita división por cero / rango degenerado

    es_cierre_sesion = pd.Series(hour == hora_cierre, index=df.index)
    es_apertura_sesion = pd.Series(hour == hora_apertura, index=df.index)

    out = pd.DataFrame(
        {
            "sess_high": sess_high,
            "sess_low": sess_low,
            "loc": loc,
            "es_cierre_sesion": es_cierre_sesion,
            "es_apertura_sesion": es_apertura_sesion,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_apertura, hora_cierre, loc_max):
    ind = indicators(df, hora_apertura, hora_cierre, loc_max)

    loc_valida = ind["loc"] < loc_max
    entries = (ind["es_cierre_sesion"] & loc_valida).fillna(False)

    exits = ind["es_apertura_sesion"].fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits