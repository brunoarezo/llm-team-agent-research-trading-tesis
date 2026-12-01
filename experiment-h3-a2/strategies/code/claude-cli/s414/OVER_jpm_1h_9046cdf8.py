import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (5, 60, "int"),
    "cierre_min": (0.1, 0.7, "float"),
    "act_max": (1.0, 2.5, "float"),
    "ret_max": (0.005, 0.05, "float"),
    "salida_barras": (1, 3, "int"),
}


def _build_day_context(df):
    """Construye, de forma estrictamente causal, las piezas necesarias para
    identificar la ultima barra de cada jornada sin usar ninguna barra
    futura.

    La clave: la 'hora de cierre esperada' de la jornada d se calcula a
    partir de la hora maxima observada en la jornada d-1 (ya totalmente
    pasada en el momento en que transcurre la jornada d). Nunca se usa la
    hora maxima de la propia jornada en curso para decidir sobre ella misma.
    """
    idx = df.index
    day_key = pd.Series(idx.normalize(), index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Hora maxima de cada jornada (agregado por dia; usado solo como
    # referencia para la jornada SIGUIENTE, nunca para la propia).
    day_max_hour = hour.groupby(day_key).transform("max")
    day_max_unique = day_max_hour.groupby(day_key).first()

    # Desplazamiento de un dia hacia adelante en la secuencia de jornadas:
    # shift(1) positivo = usar el valor del dia ANTERIOR. Estrictamente
    # causal (informacion ya cerrada y pasada).
    expected_last_hour_by_day = day_max_unique.shift(1)
    expected_last_hour = day_key.map(expected_last_hour_by_day)

    is_last_of_day = (hour == expected_last_hour) & expected_last_hour.notna()

    # Apertura de la primera barra de cada jornada: 'first' solo mira la
    # barra mas temprana del grupo, que siempre ya ocurrio en o antes de la
    # barra actual dentro del mismo dia -> causal.
    open_first_of_day = df["open"].groupby(day_key).transform("first")

    return day_key, is_last_of_day, open_first_of_day


def indicators(df, vol_window, cierre_min, act_max, ret_max, salida_barras):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    day_key, is_last_of_day, open_first_of_day = _build_day_context(df)

    rng = (high - low)
    rango_rel = (close - low) / rng.replace(0.0, np.nan)
    rango_rel = rango_rel.fillna(0.5)

    ret_sesion = close / open_first_of_day.replace(0.0, np.nan) - 1.0
    ret_sesion = ret_sesion.fillna(0.0)

    # Volumen de la ultima barra de cada jornada: solo definido en esas
    # barras; en el resto queda NaN. La media movil se calcula sobre la
    # subsecuencia de barras "ultima del dia", usando unicamente valores ya
    # observados (rolling hacia atras, min_periods=1) -> causal.
    last_bar_vol = volume.where(is_last_of_day)
    last_bar_vol_subseq = last_bar_vol.dropna()
    vol_ma_subseq = last_bar_vol_subseq.rolling(window=vol_window, min_periods=1).mean()

    vol_ma = pd.Series(np.nan, index=df.index)
    vol_ma.loc[vol_ma_subseq.index] = vol_ma_subseq.values

    actividad = volume / vol_ma.replace(0.0, np.nan)
    actividad = actividad.fillna(np.inf)

    out = pd.DataFrame(
        {
            "rango_rel": rango_rel,
            "actividad": actividad,
            "ret_sesion": ret_sesion,
            "is_last_of_day": is_last_of_day.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_window, cierre_min, act_max, ret_max, salida_barras):
    ind = indicators(df, vol_window, cierre_min, act_max, ret_max, salida_barras)

    is_last_of_day = ind["is_last_of_day"] >= 0.5
    rango_rel = ind["rango_rel"]
    actividad = ind["actividad"]
    ret_sesion = ind["ret_sesion"]

    condicion_cierre = rango_rel >= cierre_min
    condicion_actividad = actividad <= act_max
    condicion_sesion = ret_sesion >= -ret_max

    entries = is_last_of_day & condicion_cierre & condicion_actividad & condicion_sesion
    entries = entries.fillna(False)

    # Salida salida_barras barras despues de la entrada. shift(n) con n
    # positivo trae informacion PASADA hacia la posicion actual (nunca usa
    # el futuro): exits[i] = entries[i - salida_barras].
    exits = entries.shift(salida_barras, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits