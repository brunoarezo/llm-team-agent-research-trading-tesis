import pandas as pd
import numpy as np

PARAM_SPACE = {
    "percentil_rango": (0.1, 0.6, "float"),
    "n_rango": (10, 150, "int"),
    "umbral_ret": (-0.01, 0.01, "float"),
    "salida_barras": (1, 5, "int"),
}


def _session_date(df):
    return df.index.normalize()


def _bar_index_in_session(df):
    # Posición (0-indexada) de la barra dentro de su sesión, usando solo el
    # orden cronológico de barras ya vistas (cumcount no mira adelante).
    date = _session_date(df)
    return pd.Series(date, index=df.index).groupby(date).cumcount()


def _is_last_bar_of_session(df):
    # Regla de reloj fija y conocida de antemano (sesión regular 9:30-16:00,
    # barras de 1h alineadas a :30 -> última barra empieza a las 15:30).
    # No usa información de otras barras, solo el propio timestamp de la
    # barra actual, así que no hay fuga de información futura.
    idx = df.index
    return (idx.hour == 15) & (idx.minute == 30)


def indicators(df, percentil_rango, n_rango, umbral_ret, salida_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    bar_range = high - low

    # Umbral de rango comprimido: percentil calculado SOLO con barras
    # pasadas (shift(1) antes del rolling), nunca con la barra actual.
    range_threshold = (
        bar_range.shift(1).rolling(window=n_rango, min_periods=n_rango).quantile(percentil_rango)
    )

    date = _session_date(df)
    # Open de la primera barra de la sesión (siempre anterior o igual en el
    # tiempo a la barra actual dentro del mismo grupo: nunca mira al futuro).
    day_open = pd.Series(open_.values, index=df.index).groupby(date).transform("first")

    session_ret = close / day_open - 1.0

    bar_index_in_session = _bar_index_in_session(df)
    is_last_bar = _is_last_bar_of_session(df).astype(float)

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "range_threshold": range_threshold,
            "session_ret": session_ret,
            "bar_index_in_session": bar_index_in_session.astype(float),
            "is_last_bar": is_last_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, percentil_rango, n_rango, umbral_ret, salida_barras):
    ind = indicators(df, percentil_rango, n_rango, umbral_ret, salida_barras)

    is_last_bar = ind["is_last_bar"] > 0.5
    compressed = ind["bar_range"] <= ind["range_threshold"]
    weak_session = ind["session_ret"] < umbral_ret

    entries = is_last_bar & compressed & weak_session
    entries = entries.fillna(False)

    bar_index_in_session = ind["bar_index_in_session"]
    exits = bar_index_in_session == (salida_barras - 1)
    exits = exits.fillna(False)

    return entries, exits