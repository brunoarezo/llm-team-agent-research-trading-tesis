import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_window": (20, 250, "int"),
    "ret_floor": (0.01, 0.15, "float"),
}


def _session_structure(df):
    """Deriva, de forma causal (solo con barras pasadas y la propia barra
    cerrada), la estructura de sesión: primera barra del día, barra prevista
    como última del día, cierre de la primera barra del día y retorno de
    sesión acumulado hasta la barra actual.

    La "última barra del día" no puede determinarse mirando la barra
    siguiente (eso sería usar datos futuros). En su lugar se predice de
    manera causal: la hora de cierre de la sesión de AYER (ya conocida por
    completo en el momento en que hoy empieza) se usa como hora de cierre
    esperada de HOY. Como el horario de sesión del índice es estable día a
    día, la barra de hoy cuya hora coincide con esa hora esperada es, en la
    práctica, la última barra de la sesión de hoy.
    """
    idx = df.index
    day = pd.Series(idx.normalize(), index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Primera barra del día: compara solo contra la barra anterior (shift(1),
    # hacia atrás en el tiempo -> no usa información futura).
    is_new_day = day.ne(day.shift(1))
    if len(is_new_day) > 0:
        is_new_day.iloc[0] = False  # no hay día previo con el que comparar

    # Hora de la barra inmediatamente anterior al cambio de día = hora de
    # cierre real de la sesión de AYER. Es dato ya cerrado en el momento en
    # que comienza el día de hoy.
    prev_bar_hour = hour.shift(1)
    expected_last_hour = prev_bar_hour.where(is_new_day).ffill()

    is_last_of_day = is_new_day.shift(-1)  # placeholder, se sobreescribe abajo
    is_last_of_day = (hour == expected_last_hour) & expected_last_hour.notna()

    # Cierre de la primera barra de la sesión en curso, propagado hacia
    # adelante solo con información ya conocida (ffill, nunca bfill).
    close = df["close"]
    first_bar_close = close.where(is_new_day).ffill()

    session_return = close / first_bar_close - 1.0

    return is_new_day, is_last_of_day, first_bar_close, session_return


def indicators(df, ma_window, ret_floor):
    close = df["close"]
    sma = close.rolling(window=ma_window, min_periods=ma_window).mean()

    is_new_day, is_last_of_day, first_bar_close, session_return = _session_structure(df)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["first_bar_close"] = first_bar_close
    out["session_return"] = session_return
    out["is_new_day"] = is_new_day.astype(float)
    out["is_last_of_day"] = is_last_of_day.astype(float)
    out["ret_floor_level"] = -float(ret_floor)
    return out


def generate_signals(df, ma_window, ret_floor):
    close = df["close"]
    sma = close.rolling(window=ma_window, min_periods=ma_window).mean()

    is_new_day, is_last_of_day, first_bar_close, session_return = _session_structure(df)

    structure_ok = sma.notna() & session_return.notna()

    entries = (
        is_last_of_day
        & structure_ok
        & (close > sma)
        & (session_return > -float(ret_floor))
    ).fillna(False)

    # Salida: al cierre de la primera barra de la sesión siguiente, que es
    # exactamente la barra que sigue a la entrada (una sola barra de
    # tenencia sobre el hueco nocturno).
    exits = is_new_day.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits