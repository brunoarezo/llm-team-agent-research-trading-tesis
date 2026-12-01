import pandas as pd
import numpy as np

PARAM_SPACE = {
    # Umbral de retorno de sesión (negativo) por debajo del cual se considera "sesión débil"
    "return_threshold": (-0.02, 0.02, "float"),
    # Fracción del rango alto-bajo de la sesión que define la "zona baja" (p.ej. 1/3)
    "range_threshold": (0.15, 0.5, "float"),
}


def _session_day(df):
    # Etiqueta de sesión (día calendario) para cada barra, derivada solo del índice.
    return pd.Series(pd.DatetimeIndex(df.index).date, index=df.index)


def indicators(df, return_threshold, range_threshold):
    day = _session_day(df)

    # --- Detección de la última barra de cada sesión, sin usar información futura ---
    # Para cada día ya completado, su minuto-del-día de la última barra observada.
    minutes_of_day = pd.Series(
        df.index.hour * 60 + df.index.minute, index=df.index
    )
    # Última barra observada de cada día calendario (agregación por día ya transcurrido).
    day_last_minute = minutes_of_day.groupby(day).last()
    # Se usa el valor del día ANTERIOR (shift a nivel diario = información ya pasada)
    # como referencia de "minuto de cierre de sesión" esperado para el día actual.
    day_last_minute_prev = day_last_minute.shift(1)
    expected_close_minute = day.map(day_last_minute_prev)
    is_last_bar_of_session = (minutes_of_day == expected_close_minute).fillna(False)

    # --- Detección de la primera barra de cada sesión (comparación solo con el pasado) ---
    is_first_bar_of_session = day.ne(day.shift(1)).fillna(True)

    # --- Retorno de la sesión en curso, usando solo barras ya cerradas ---
    # Apertura de la primera barra del día (constante dentro del día, disponible desde
    # que ocurre esa primera barra, nunca usa barras futuras).
    session_open = df["open"].groupby(day).transform("first")
    session_return = (df["close"] - session_open) / session_open

    # --- Rango alto-bajo de la sesión ACUMULADO hasta la barra actual (expanding) ---
    session_high_so_far = df["high"].groupby(day).cummax()
    session_low_so_far = df["low"].groupby(day).cummin()
    session_range = session_high_so_far - session_low_so_far
    safe_range = session_range.replace(0.0, np.nan)
    bar_position_in_range = (df["close"] - session_low_so_far) / safe_range
    bar_position_in_range = bar_position_in_range.fillna(1.0)  # rango nulo -> no está en zona baja

    is_weak_session = (session_return < return_threshold) | (
        bar_position_in_range < range_threshold
    )

    out = pd.DataFrame(
        {
            "session_return": session_return,
            "session_high_so_far": session_high_so_far,
            "session_low_so_far": session_low_so_far,
            "bar_position_in_range": bar_position_in_range,
            "is_first_bar_of_session": is_first_bar_of_session.astype(bool),
            "is_last_bar_of_session": is_last_bar_of_session.astype(bool),
            "is_weak_session": is_weak_session.astype(bool),
        },
        index=df.index,
    )
    return out


def generate_signals(df, return_threshold, range_threshold):
    ind = indicators(df, return_threshold, range_threshold)

    entries = ind["is_last_bar_of_session"] & ind["is_weak_session"]
    exits = ind["is_first_bar_of_session"]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits