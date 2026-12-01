import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "session_open_hour": (0, 10, "int"),
    "session_close_hour": (14, 22, "int"),
    "pos_max": (0.15, 0.85, "float"),
    "hold_bars": (1, 5, "int"),
}


def _session_context(df, session_open_hour, session_close_hour):
    """
    Construye, de forma causal, la posicion del cierre dentro del rango
    de la sesion regular en curso.

    - 'hour' y 'date' se derivan del propio timestamp de cada barra, que
      se conoce en el instante en que esa barra cierra: no hay lookahead.
    - session_high/session_low se calculan con un expanding() agrupado por
      dia, usando solo barras de sesion regular ya cerradas hasta la barra
      actual (incluida). Nunca se mira hacia adelante.
    """
    hour = df.index.hour
    date = df.index.normalize()

    in_regular = (hour >= session_open_hour) & (hour <= session_close_hour)
    is_open_bar = pd.Series(hour == session_open_hour, index=df.index)
    is_close_bar = pd.Series(hour == session_close_hour, index=df.index)

    regular = df.loc[in_regular]
    regular_dates = date[in_regular]

    grp = regular.groupby(regular_dates)
    session_high = grp["high"].expanding().max().reset_index(level=0, drop=True)
    session_low = grp["low"].expanding().min().reset_index(level=0, drop=True)

    session_high = session_high.reindex(df.index)
    session_low = session_low.reindex(df.index)

    rng = session_high - session_low
    close_pos = (df["close"] - session_low) / rng.replace(0, np.nan)

    return close_pos, is_open_bar, is_close_bar


def indicators(df, session_open_hour, session_close_hour, pos_max, hold_bars):
    close_pos, is_open_bar, is_close_bar = _session_context(
        df, session_open_hour, session_close_hour
    )

    out = pd.DataFrame(index=df.index)
    out["session_close_pos"] = close_pos
    out["is_session_open_bar"] = is_open_bar.astype(float)
    out["is_session_close_bar"] = is_close_bar.astype(float)
    return out


def generate_signals(df, session_open_hour, session_close_hour, pos_max, hold_bars):
    close_pos, is_open_bar, is_close_bar = _session_context(
        df, session_open_hour, session_close_hour
    )

    # Entrada: en la ULTIMA barra de la sesion regular del dia (hour ==
    # session_close_hour), si el cierre quedo en la parte baja del rango
    # de esa sesion completa (ya cerrada en ese mismo instante).
    entries = (is_close_bar & (close_pos < pos_max)).fillna(False)
    entries = entries.reindex(df.index, fill_value=False)

    # Salida: hold_bars bars despues de la PRIMERA barra de la sesion
    # regular siguiente (hour == session_open_hour). shift(hold_bars - 1)
    # con lag positivo solo mira hacia atras (bar actual = valor de
    # 'hold_bars-1' barras antes), por lo que sigue siendo causal.
    exit_base = is_open_bar
    exits = exit_base.shift(hold_bars - 1)
    exits = exits.fillna(False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits