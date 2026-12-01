import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "q": (0.3, 0.9, "float"),          # fraccion del rango diario que debe superar el cierre
    "rango_max": (0.02, 0.15, "float"),  # rango diario maximo (high-low)/close permitido para entrar
    "max_bars": (2, 10, "int"),        # barras maximas de tenencia antes de forzar la salida (festivos)
}

# Hora (en la zona horaria del indice) en la que arranca la ultima barra de 1h
# de la sesion regular de EEUU (9:30-16:00 -> ultima barra 15:00-16:00).
_CLOSE_HOUR = 15


def _session_id(df):
    # Identificador de sesion por fecha del indice (no usa informacion futura).
    return pd.Series(df.index.date, index=df.index)


def indicators(df, q, rango_max, max_bars):
    session = _session_id(df)

    # Maximo/minimo acumulado DENTRO de la sesion, usando solo barras cerradas
    # hasta la actual (cummax/cummin son estrictamente causales).
    high_day = df["high"].groupby(session).cummax()
    low_day = df["low"].groupby(session).cummin()

    range_day = high_day - low_day
    range_pct = range_day / df["close"]

    threshold_price = low_day + q * range_day

    # Primera barra de la sesion: se detecta comparando con la sesion de la
    # barra ANTERIOR (shift(1) hacia el pasado), nunca hacia el futuro.
    is_first_bar_day = (session != session.shift(1)).fillna(True)

    # Ultima barra de la sesion regular: se define por horario fijo de mercado
    # (dato del propio timestamp de la barra, no informacion futura ni
    # estadistico calculado sobre toda la serie).
    is_last_bar_day = pd.Series(df.index.hour == _CLOSE_HOUR, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["high_day"] = high_day
    out["low_day"] = low_day
    out["range_day"] = range_day
    out["range_pct"] = range_pct
    out["threshold_price"] = threshold_price
    out["is_first_bar_day"] = is_first_bar_day.astype(float)
    out["is_last_bar_day"] = is_last_bar_day.astype(float)
    return out


def generate_signals(df, q, rango_max, max_bars):
    ind = indicators(df, q, rango_max, max_bars)

    close = df["close"].values
    threshold_price = ind["threshold_price"].values
    range_pct = ind["range_pct"].values
    is_first_bar_day = ind["is_first_bar_day"].values.astype(bool)
    is_last_bar_day = ind["is_last_bar_day"].values.astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            # Salida normal: primera barra de la sesion siguiente.
            # Salida forzada: si se supero max_bars sin poder cerrar (festivos).
            if is_first_bar_day[i] or bars_held >= max_bars:
                exits[i] = True
                in_position = False
                bars_held = 0
            continue

        # Solo se evalua la entrada en la ultima barra de la sesion regular.
        if is_last_bar_day[i] and not np.isnan(threshold_price[i]):
            condicion_cierre_fuerte = close[i] > threshold_price[i]
            condicion_rango_no_extremo = range_pct[i] <= rango_max
            if condicion_cierre_fuerte and condicion_rango_no_extremo:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits