import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (9, 15, "int"),      # hora del día (NY) en la que se evalúa la entrada
    "k": (1, 4, "int"),                  # nº de barras previas de la sesión usadas para el retorno acumulado
    "umbral": (0.001, 0.008, "float"),   # umbral de debilidad del tramo previo (retorno negativo)
    "n": (5, 40, "int"),                 # nº de sesiones pasadas para la media de volumen por hora
}


def indicators(df, hora_entrada, k, umbral, n):
    hour = pd.Series(df.index.hour, index=df.index)
    session_date = pd.Series(df.index.date, index=df.index)

    close = df["close"]
    volume = df["volume"]

    # Cierre de la última barra cerrada y de la barra k+1 posiciones atrás, dentro de la MISMA sesión
    close_prev = close.groupby(session_date).shift(1)
    close_prev_k = close.groupby(session_date).shift(1 + k)
    cum_return_k = (close_prev - close_prev_k) / close_prev_k

    # Posición de cada barra dentro de su sesión (0 = apertura de sesión)
    bar_position = df.groupby(session_date).cumcount()

    # Media histórica de volumen para "esa hora", usando solo sesiones ANTERIORES (shift antes de rolling)
    avg_vol_hour = volume.groupby(hour).transform(
        lambda s: s.shift(1).rolling(n, min_periods=n).mean()
    )

    # Volumen de la última barra cerrada, y la media histórica correspondiente a la hora de esa barra
    last_bar_volume = volume.groupby(session_date).shift(1)
    avg_vol_hour_prev = avg_vol_hour.shift(1)

    volume_ratio = last_bar_volume / avg_vol_hour_prev

    out = pd.DataFrame(
        {
            "cum_return_k": cum_return_k,
            "bar_position": bar_position,
            "last_bar_volume": last_bar_volume,
            "avg_vol_hour_prev": avg_vol_hour_prev,
            "volume_ratio": volume_ratio,
            "hour": hour.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, k, umbral, n):
    ind = indicators(df, hora_entrada, k, umbral, n)
    hour = pd.Series(df.index.hour, index=df.index)
    session_date = pd.Series(df.index.date, index=df.index)

    is_entry_hour = hour == hora_entrada
    enough_bars = ind["bar_position"] >= (k + 1)
    weak_prior = ind["cum_return_k"] <= -umbral
    low_volume = ind["volume_ratio"] < 1.0

    entries = (is_entry_hour & enough_bars & weak_prior & low_volume).fillna(False)

    # Última barra de cada sesión (para salir sin overnight)
    pos_series = df.groupby(session_date).cumcount()
    size_series = df.groupby(session_date)["close"].transform("size")
    is_last_bar = pos_series == (size_series - 1)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = pd.Series(is_last_bar, index=df.index).fillna(False).astype(bool)

    return entries, exits