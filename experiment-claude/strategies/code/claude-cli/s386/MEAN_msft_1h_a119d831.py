import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_lookback": (5, 30, "int"),
    "drop_mult": (1.0, 3.0, "float"),
    "quartile_thresh": (0.10, 0.40, "float"),
    "sma_length": (20, 100, "int"),
}


def _session_components(df):
    """Construye las series de sesión (sin usar información futura)."""
    dates = pd.Series(df.index.date, index=df.index)

    # Número de barra dentro de la sesión (0-indexado)
    bar_number = dates.groupby(dates).cumcount()
    bar_number = pd.Series(
        df.groupby(dates).cumcount().values, index=df.index
    )

    # Apertura de sesión = primer open del día (conocido desde la 1ra barra)
    session_open = df.groupby(dates)["open"].transform("first")

    # High/Low materializados hasta la barra actual (expanding, sin mirar adelante)
    session_high_so_far = df.groupby(dates)["high"].cummax()
    session_low_so_far = df.groupby(dates)["low"].cummin()
    session_range_so_far = session_high_so_far - session_low_so_far

    return dates, bar_number, session_open, session_high_so_far, session_low_so_far, session_range_so_far


def indicators(df, range_lookback, drop_mult, quartile_thresh, sma_length):
    (
        dates,
        bar_number,
        session_open,
        session_high_so_far,
        session_low_so_far,
        session_range_so_far,
    ) = _session_components(df)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Posición del cierre dentro del rango de sesión materializado hasta la barra actual
    safe_range = session_range_so_far.replace(0.0, np.nan)
    position_in_range = (close - session_low_so_far) / safe_range
    position_in_range = position_in_range.fillna(1.0)  # sin rango aun -> no es caída

    # Rango medio de las últimas N barras, usando solo barras pasadas (shift antes del rolling)
    bar_range = high - low
    avg_range = bar_range.shift(1).rolling(range_lookback, min_periods=range_lookback).mean()

    # Caída acumulada desde la apertura de la sesión actual
    cum_drop = session_open - close

    # Cierre de sesión anterior y SMA de cierres de sesión (calculados sobre cierres diarios
    # ya conocidos y desplazados un día para no usar la sesión en curso)
    daily_close = df.groupby(dates)["close"].last()
    prior_daily_close = daily_close.shift(1)
    prior_daily_sma = daily_close.shift(1).rolling(sma_length, min_periods=sma_length).mean()

    prior_session_close = dates.map(prior_daily_close)
    prior_sma = dates.map(prior_daily_sma)

    # Punto medio del rango de sesión materializado
    session_mid = (session_high_so_far + session_low_so_far) / 2.0

    out = pd.DataFrame(
        {
            "bar_number": bar_number,
            "session_open": session_open,
            "session_high_so_far": session_high_so_far,
            "session_low_so_far": session_low_so_far,
            "session_range_so_far": session_range_so_far,
            "position_in_range": position_in_range,
            "avg_range": avg_range,
            "cum_drop": cum_drop,
            "prior_session_close": prior_session_close,
            "prior_sma": prior_sma,
            "session_mid": session_mid,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_lookback, drop_mult, quartile_thresh, sma_length):
    ind = indicators(df, range_lookback, drop_mult, quartile_thresh, sma_length)
    close = df["close"]

    bar_number = ind["bar_number"]

    # Tramo medio de la sesión: excluye la primera barra y las dos últimas (7 barras: 0..6)
    mid_session = (bar_number >= 2) & (bar_number <= 4)

    bottom_quartile = ind["position_in_range"] <= quartile_thresh

    drop_condition = ind["cum_drop"] > (drop_mult * ind["avg_range"])

    trend_filter = ind["prior_session_close"] > ind["prior_sma"]

    raw_signal = mid_session & bottom_quartile & drop_condition & trend_filter
    raw_signal = raw_signal.fillna(False)

    # Entrada en la apertura de la barra siguiente a la que dispara la señal
    entries = raw_signal.shift(1).fillna(False)

    # Salida: penúltima barra de la sesión (bar_number == 5) o recuperación del punto medio
    last_but_one_bar = bar_number == 5
    mid_recovery = close >= ind["session_mid"]
    exits = (last_but_one_bar | mid_recovery).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits