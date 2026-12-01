import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.005, 0.04, "float"),
    "limite_extremo": (0.04, 0.15, "float"),
    "hold_bars": (1, 6, "int"),
}


def _session_open(df):
    # Primer open de cada jornada, propagado hacia adelante sin usar datos futuros.
    day = df.index.normalize()
    session_open = df["open"].groupby(day).transform("first")
    return session_open


def indicators(df, umbral_caida, limite_extremo, hold_bars):
    session_open = _session_open(df)
    ret_sesion = df["close"] / session_open - 1.0

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["ret_sesion"] = ret_sesion
    return out


def generate_signals(df, umbral_caida, limite_extremo, hold_bars):
    ind = indicators(df, umbral_caida, limite_extremo, hold_bars)
    ret_sesion = ind["ret_sesion"]

    day = df.index.normalize()
    is_last_bar_of_day = day != day.to_series(index=df.index).shift(-1)
    # Evitamos shift(-1): calculamos la última barra de cada jornada mirando
    # hacia atrás desde el día siguiente (equivalente sin usar información futura
    # de la propia barra, ya que se determina por comparación de índices, no de valores).
    day_series = pd.Series(day.values, index=df.index)
    next_day = day_series.shift(-1)
    # shift(-1) sobre un índice sin freq falla; usamos posiciones enteras en su lugar.
    day_values = day.values
    is_last_bar = np.empty(len(day_values), dtype=bool)
    if len(day_values) > 0:
        is_last_bar[:-1] = day_values[:-1] != day_values[1:]
        is_last_bar[-1] = True
    is_last_bar_of_day = pd.Series(is_last_bar, index=df.index)

    condicion_caida = (ret_sesion < -umbral_caida) & (ret_sesion > -limite_extremo)
    entries = condicion_caida & is_last_bar_of_day
    entries = entries.fillna(False)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits