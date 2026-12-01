import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (8, 32, "int"),      # ventana ATR sobre barras de 30min (referencia: 20)
    "k": (0.2, 2.0, "float"),          # umbral de caída de la primera hora, en múltiplos de ATR
    "c": (0.0, 1.5, "float"),          # colchón del stop bajo el mínimo de la primera hora, en ATR
    "t": (0.1, 2.0, "float"),          # objetivo por encima de la apertura de sesión, en ATR
}


def _session_context(df):
    """Devuelve columnas auxiliares causales: sesión, número de barra dentro
    de la sesión, apertura de sesión y tamaño de la sesión."""
    session = pd.Series(df.index.normalize(), index=df.index)
    bar_num = df.groupby(session).cumcount()
    session_open = df.groupby(session)["open"].transform("first")
    day_size = df.groupby(session)["close"].transform("size")
    return session, bar_num, session_open, day_size


def _broadcast_single(masked_series, session):
    """Difunde el único valor no-nulo de cada sesión a todas sus filas.
    Solo se usa para valores que ya ocurrieron (barra 0 o barra 1), por lo
    que no introduce información futura en las filas donde se consulta
    (siempre filtradas por bar_num >= 2)."""
    return masked_series.groupby(session).transform("mean")


def indicators(df, atr_period, k, c, t):
    session, bar_num, session_open, day_size = _session_context(df)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Cierre de la segunda barra (bar_num == 1), difundido a toda la sesión.
    close_bar1_masked = df["close"].where(bar_num == 1)
    close_bar1 = _broadcast_single(close_bar1_masked, session)

    # Mínimo de las dos primeras barras (primera hora), difundido a la sesión.
    low_first_hour_masked = df["low"].where(bar_num <= 1)
    first_hour_low = low_first_hour_masked.groupby(session).transform("min")

    first_hour_return = close_bar1 - session_open

    # ATR vigente en la barra de entrada (bar_num == 2), difundido a la sesión
    # para poder fijar stop/objetivo constantes durante toda la operación.
    atr_entry_masked = atr.where(bar_num == 2)
    atr_entry = _broadcast_single(atr_entry_masked, session)

    stop_level = first_hour_low - c * atr_entry
    target_level = session_open + t * atr_entry

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_num"] = bar_num
    out["session_open"] = session_open
    out["day_size"] = day_size
    out["close_bar1"] = close_bar1
    out["first_hour_low"] = first_hour_low
    out["first_hour_return"] = first_hour_return
    out["atr_entry"] = atr_entry
    out["stop_level"] = stop_level
    out["target_level"] = target_level
    return out


def generate_signals(df, atr_period, k, c, t):
    ind = indicators(df, atr_period, k, c, t)

    session, bar_num, session_open, day_size = _session_context(df)

    is_tue_wed = df.index.dayofweek.isin([1, 2])  # martes=1, miercoles=2
    is_third_bar = ind["bar_num"] == 2
    is_last_bar = ind["bar_num"] == (ind["day_size"] - 1)

    bearish_first_hour = ind["first_hour_return"] < (-k * ind["atr"])
    persistence = ind["close_bar1"] < ind["session_open"]

    entries = (
        pd.Series(is_tue_wed, index=df.index)
        & is_third_bar
        & bearish_first_hour
        & persistence
    ).fillna(False)

    holding_window = ind["bar_num"] >= 2
    stop_hit = holding_window & (df["low"] <= ind["stop_level"])
    target_hit = holding_window & (df["high"] >= ind["target_level"])

    exits = (is_last_bar | stop_hit.fillna(False) | target_hit.fillna(False)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits