import pandas as pd
import numpy as np

PARAM_SPACE = {
    "intraday_max": (-0.5, 0.5, "float"),
    "bars_per_session": (10, 20, "int"),
}


def _session_first_bar_flag(df, bars_per_session):
    n = len(df)
    idx = np.arange(n)
    is_first = (idx % bars_per_session) == 0
    return is_first


def indicators(df, intraday_max, bars_per_session):
    close = df["close"]
    n = len(df)
    idx = np.arange(n)

    is_first_bar = _session_first_bar_flag(df, bars_per_session)
    is_last_bar = (idx % bars_per_session) == (bars_per_session - 1)

    session_id = idx // bars_per_session

    # Precio de apertura de la sesión (close de la primera barra de esa sesión),
    # propagado hacia adelante dentro de la propia sesión: solo usa información
    # ya conocida en cada barra (no mira hacia el futuro).
    first_bar_close = pd.Series(np.where(is_first_bar, close.values, np.nan), index=df.index)
    session_open = first_bar_close.groupby(session_id).ffill()

    # Retorno intradía acumulado hasta la barra actual, dentro de la sesión.
    intraday_return = (close / session_open - 1.0) * 100.0

    out = pd.DataFrame(index=df.index)
    out["session_id"] = session_id
    out["is_first_bar"] = is_first_bar
    out["is_last_bar"] = is_last_bar
    out["session_open"] = session_open
    out["intraday_return"] = intraday_return
    return out


def generate_signals(df, intraday_max, bars_per_session):
    ind = indicators(df, intraday_max, bars_per_session)

    is_last_bar = ind["is_last_bar"]
    is_first_bar = ind["is_first_bar"]
    intraday_return = ind["intraday_return"]

    # Entrada: cierre de la última barra de 30min de la sesión regular,
    # condicionado a que el retorno intradía de esa sesión (medido en esa
    # misma barra, con el open de la propia sesión, ambos ya conocidos)
    # sea inferior al umbral.
    entries = is_last_bar & (intraday_return < intraday_max)

    # Salida: cierre de la primera barra de 30min de la siguiente sesión.
    exits = is_first_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits