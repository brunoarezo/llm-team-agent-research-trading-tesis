import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (-0.03, 0.03, "float"),
    "bars_per_day": (5, 9, "int"),
}


def _session_return(df, bars_per_day):
    # Retorno de la propia sesión: cierre de la última barra vs apertura de la
    # primera barra del mismo día, usando solo barras ya cerradas del día actual.
    day = df.index.normalize()
    day_open = df["open"].groupby(day).transform("first")
    # posición de la barra dentro del día (0-indexada)
    bar_pos = df.groupby(day).cumcount()
    is_last_bar = bar_pos == (bars_per_day - 1)

    session_ret = (df["close"] - day_open) / day_open
    return session_ret, is_last_bar


def indicators(df, umbral_ret, bars_per_day):
    session_ret, is_last_bar = _session_return(df, bars_per_day)

    out = pd.DataFrame(index=df.index)
    out["session_ret"] = session_ret
    out["is_last_bar"] = is_last_bar.astype(float)
    out["umbral_ret"] = umbral_ret
    return out


def generate_signals(df, umbral_ret, bars_per_day):
    session_ret, is_last_bar = _session_return(df, bars_per_day)

    day = df.index.normalize()
    bar_pos = df.groupby(day).cumcount()
    is_first_bar = bar_pos == 0

    # Entrada: en el cierre de la última barra de 1h de la sesión, si el
    # retorno de esa propia sesión (ya conocido, sin datos futuros) es menor
    # que el umbral -> sesión débil o plana.
    entries = is_last_bar & (session_ret < umbral_ret)
    entries = entries.fillna(False)

    # Salida: en el cierre de la primera barra de 1h de la sesión siguiente
    # (hold fijo de 1 barra tras la reapertura). Como entries está marcado en
    # la última barra del día t, la salida cae en la primera barra del día t+1,
    # que es simplemente "la barra siguiente a una entrada".
    exits = entries.shift(1).fillna(False) & is_first_bar

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits