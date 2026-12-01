import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (13, 15, "int"),
    "tendencia_n": (10, 60, "int"),
    "rango_mult": (0.8, 2.5, "float"),
    "hold_bars": (10, 20, "int"),
}


def _session_range(df):
    # Rango de la sesión en curso (máximo - mínimo de las barras desde la
    # última reapertura hasta la barra actual, ambas ya cerradas incluida
    # la actual). Se detecta el inicio de sesión por caída en la hora.
    hours = df.index.hour
    new_session = pd.Series(hours, index=df.index).ne(pd.Series(hours, index=df.index).shift(1))
    new_session.iloc[0] = True
    # id de sesión incremental
    session_id = new_session.cumsum()

    high = df["high"]
    low = df["low"]
    cummax = high.groupby(session_id).cummax()
    cummin = low.groupby(session_id).cummin()
    session_range = cummax - cummin
    return session_id, session_range


def indicators(df, hora_cierre, tendencia_n, rango_mult, hold_bars):
    close = df["close"]

    sma_tendencia = close.rolling(tendencia_n, min_periods=tendencia_n).mean()

    session_id, session_range = _session_range(df)

    # Rango final de cada sesión (valor de la última barra de esa sesión),
    # propagado hacia adelante solo dentro de esa misma sesión usando datos
    # ya cerrados: tomamos el rango acumulado tal cual en cada barra, que en
    # la barra de cierre de sesión coincide con el rango total de la sesión.
    is_close_bar = df.index.hour == hora_cierre

    # Serie con el rango de sesión completa, solo definida en las barras de
    # cierre de sesión; el resto NaN.
    closed_session_range = session_range.where(is_close_bar)

    # Media móvil de los últimos 20 rangos de sesión completa observados
    # hasta la barra actual (sin mirar al futuro): forward-fill del último
    # valor conocido de cada sesión cerrada, y sobre esa serie de valores
    # por sesión, media de las últimas 20 apariciones.
    session_range_series = closed_session_range.dropna()
    avg_range_20 = session_range_series.rolling(20, min_periods=20).mean()
    # Alinear: en cada barra de cierre, el promedio de las 20 sesiones
    # anteriores (sin incluir la actual) para comparar de forma justa.
    avg_range_20_prev = avg_range_20.shift(1)

    avg_range_full = pd.Series(np.nan, index=df.index)
    avg_range_full.loc[avg_range_20_prev.index] = avg_range_20_prev
    avg_range_full = avg_range_full.ffill()

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["session_range"] = session_range
    out["closed_session_range"] = closed_session_range
    out["avg_range_20_prev"] = avg_range_full
    out["is_close_bar"] = is_close_bar.astype(float)
    out["session_id"] = session_id.astype(float)
    return out


def generate_signals(df, hora_cierre, tendencia_n, rango_mult, hold_bars):
    ind = indicators(df, hora_cierre, tendencia_n, rango_mult, hold_bars)
    close = df["close"]

    is_close_bar = ind["is_close_bar"].astype(bool)
    trend_ok = close > ind["sma_tendencia"]
    range_ok = ind["session_range"] < (rango_mult * ind["avg_range_20_prev"])

    entries = is_close_bar & trend_ok & range_ok
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]

    exits = pd.Series(False, index=df.index)
    exits.iloc[exit_positions] = True

    return entries, exits