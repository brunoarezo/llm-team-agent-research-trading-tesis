import pandas as pd
import numpy as np

# Horas fijas del diseño de la estrategia (no son parámetros libres: son
# convenciones de calendario del mercado, no algo que deba optimizarse).
HOUR_NY_CLOSE = 22   # cierre de sesión de Nueva York (22:00 CET)
HOUR_TOKYO_FIX = 7   # cierre de la barra de las 07:00 CET (fixing/rollover asiático)
HOUR_LONDON_OPEN = 8 # apertura de Londres, entrada
HOUR_SESSION_EXIT = 17  # cierre forzado de la posición (17:00 CET)

PARAM_SPACE = {
    "N": (10, 60, "int"),
    "d": (0.3, 3.0, "float"),
}


def _overnight_components(df):
    """Calcula, sin usar información futura, la referencia de cierre de
    Nueva York, el cierre de la barra de las 07:00 CET y el rendimiento
    nocturno entre ambos."""
    hour = df.index.hour
    close = df["close"]

    # Precio de referencia = último cierre de la barra de 22:00 CET,
    # arrastrado hacia adelante (ffill) hasta la siguiente actualización.
    ny_close_at_2200 = close.where(hour == HOUR_NY_CLOSE)
    ny_close_ref = ny_close_at_2200.ffill()

    # Cierre de la barra de las 07:00 CET (NaN el resto del tiempo).
    morning_close_at_0700 = close.where(hour == HOUR_TOKYO_FIX)

    # Rendimiento nocturno, definido solo en la barra de las 07:00 CET.
    overnight_return_raw = (morning_close_at_0700 / ny_close_ref) - 1.0

    return hour, ny_close_ref, overnight_return_raw


def indicators(df, N, d):
    hour, ny_close_ref, overnight_return_raw = _overnight_components(df)

    # Serie diaria (solo filas de las 07:00 CET) para calcular la
    # desviación típica de los últimos N desplazamientos nocturnos,
    # excluyendo el dato del propio día (shift(1) evita cualquier fuga
    # de información presente/futura).
    overnight_daily = overnight_return_raw.dropna()
    overnight_std_daily = (
        overnight_daily.rolling(window=N, min_periods=N).std().shift(1)
    )
    overnight_std = overnight_std_daily.reindex(df.index).ffill()

    # El rendimiento nocturno del día se conoce en cuanto cierra la barra
    # de las 07:00 CET; se arrastra (ffill) durante el resto de la sesión.
    overnight_return = overnight_return_raw.ffill()

    threshold = -d * overnight_std

    out = pd.DataFrame(index=df.index)
    out["ny_close_ref"] = ny_close_ref
    out["overnight_return"] = overnight_return
    out["overnight_std"] = overnight_std
    out["threshold"] = threshold
    return out


def generate_signals(df, N, d):
    ind = indicators(df, N, d)
    hour = df.index.hour
    close = df["close"]

    overnight_return = ind["overnight_return"]
    overnight_std = ind["overnight_std"]
    ny_close_ref = ind["ny_close_ref"]

    valid = overnight_return.notna() & overnight_std.notna() & (overnight_std > 0)

    # Entrada: apertura de Londres, tras una venta nocturna excesiva
    # (desplazamiento negativo mayor que d desviaciones típicas).
    entries = (
        (hour == HOUR_LONDON_OPEN)
        & valid
        & (overnight_return < -d * overnight_std)
    )
    entries = entries.fillna(False)

    # Salida: cierre forzado a las 17:00 CET, o antes si el precio recupera
    # por completo el desplazamiento nocturno (alcanza el cierre de Nueva
    # York previo). Solo se evalúa dentro de la ventana de sesión del día
    # (entre la apertura de Londres y el cierre de las 17:00 CET).
    in_session_window = (hour >= HOUR_LONDON_OPEN) & (hour <= HOUR_SESSION_EXIT)
    recovered = in_session_window & ny_close_ref.notna() & (close >= ny_close_ref)
    time_exit = hour == HOUR_SESSION_EXIT

    exits = (time_exit | recovered).fillna(False)

    return entries, exits