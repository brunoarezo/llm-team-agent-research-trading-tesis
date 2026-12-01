import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos_thr": (0.5, 0.95, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_n": (5, 30, "int"),
}


def _session_frame(df):
    """
    Construye, sin usar información futura, las series necesarias para
    identificar la sesión de contado de EE.UU. sobre barras de 1h:

    - is_open_bar / is_close_bar: la hora del día que marca el primer y el
      último bar de cada sesión se obtiene como el mínimo y el máximo de
      `hour` observados en el índice completo. Esto es un dato de calendario
      fijo (el horario de apertura/cierre del mercado), no un dato de precio
      futuro: en tiempo real ya se sabe de antemano a qué hora cierra la
      sesión, igual que se sabe qué día de la semana es.
    - day_high / day_low / day_range: máximo/mínimo acumulados (cummax/
      cummin) DENTRO de cada día natural. Al ser acumulados hacia atrás,
      en cualquier barra solo reflejan barras ya cerradas de esa misma
      sesión (en la última barra del día coinciden con el rango completo
      de la jornada, que es justo el momento en que se usan).
    """
    hours = df.index.hour
    open_hour = int(hours.min())
    close_hour = int(hours.max())

    is_open_bar = pd.Series(hours == open_hour, index=df.index)
    is_close_bar = pd.Series(hours == close_hour, index=df.index)

    day_key = pd.Series(df.index.date, index=df.index)
    day_high = df["high"].groupby(day_key).cummax()
    day_low = df["low"].groupby(day_key).cummin()
    day_range = day_high - day_low

    return day_high, day_low, day_range, is_open_bar, is_close_bar


def indicators(df, close_pos_thr, vol_mult, vol_n):
    day_high, day_low, day_range, is_open_bar, is_close_bar = _session_frame(df)

    range_safe = day_range.where(day_range > 0)
    pos_in_range = (df["close"] - day_low) / range_safe

    # Rango final de cada sesión ya cerrada (valor tomado únicamente en la
    # barra de cierre de cada jornada), y su media móvil sobre las
    # `vol_n` sesiones ANTERIORES (shift(1) sobre la serie de sesiones,
    # es decir, se excluye la jornada actual: solo se compara contra el
    # pasado, nunca contra sí misma).
    session_final_range = day_range[is_close_bar]
    avg_session_range = (
        session_final_range.rolling(vol_n, min_periods=vol_n)
        .mean()
        .shift(1)
        .reindex(df.index)
    )

    out = pd.DataFrame(index=df.index)
    out["day_high"] = day_high
    out["day_low"] = day_low
    out["day_range"] = day_range
    out["pos_in_range"] = pos_in_range
    out["avg_session_range"] = avg_session_range
    out["is_open_bar"] = is_open_bar.astype(int)
    out["is_close_bar"] = is_close_bar.astype(int)
    return out


def generate_signals(df, close_pos_thr, vol_mult, vol_n):
    ind = indicators(df, close_pos_thr, vol_mult, vol_n)

    is_close_bar = ind["is_close_bar"].astype(bool)
    day_range = ind["day_range"]
    pos_in_range = ind["pos_in_range"]
    avg_session_range = ind["avg_session_range"]

    # Condición de entrada evaluada solo en la barra de cierre de la sesión
    # de contado: cierre en la parte alta del rango de la jornada, y rango
    # de la jornada que no sea un outlier extremo frente a las `vol_n`
    # sesiones previas.
    raw_entry = (
        is_close_bar
        & (pos_in_range >= close_pos_thr)
        & avg_session_range.notna()
        & (day_range <= vol_mult * avg_session_range)
    ).fillna(False)

    raw_vals = raw_entry.to_numpy()
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Hold fijo de una barra: se entra en el cierre de la barra de cierre
    # de sesión y se sale en el cierre de la barra siguiente (la primera
    # tras la reapertura). Al ser una regla basada en la POSICIÓN de la
    # barra siguiente en los datos -y no en un salto de tiempo fijo- salta
    # automáticamente fines de semana y festivos sin necesitar un parámetro
    # de horas libre.
    in_position = False
    for i in range(n):
        if in_position:
            exits[i] = True
            in_position = False
            continue
        if raw_vals[i]:
            entries[i] = True
            in_position = True

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)