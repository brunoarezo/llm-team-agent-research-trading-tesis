import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sesion_ini": (0, 6, "int"),
    "sesion_fin": (5, 11, "int"),
    "atr_n": (5, 40, "int"),
    "k_calma": (0.5, 2.5, "float"),
}


def _session_bounds(df, sesion_ini, sesion_fin):
    """Devuelve arrays booleanos: primera y ultima barra de cada sesion de contado."""
    hours = df.index.hour
    in_session = (hours >= sesion_ini) & (hours <= sesion_fin)
    session_date = df.index.normalize()
    # id de sesion: cambia cuando cambia la fecha del dia, solo valido dentro de la sesion
    is_first = in_session & ((~in_session.to_series().shift(1).fillna(False).values) |
                              (session_date != pd.Series(session_date).shift(1).values))
    is_last = in_session & ((~in_session.to_series().shift(-1).fillna(False).values * 0).astype(bool))
    return in_session, is_first


def _compute_session_flags(df, sesion_ini, sesion_fin):
    hours = df.index.hour
    dates = df.index.normalize()
    in_session = (hours >= sesion_ini) & (hours <= sesion_fin)

    in_session_series = pd.Series(in_session, index=df.index)
    dates_series = pd.Series(dates, index=df.index)

    prev_in_session = in_session_series.shift(1).fillna(False)
    prev_date = dates_series.shift(1)
    next_in_session = in_session_series.shift(-1).fillna(False)
    next_date = dates_series.shift(-1)

    # primera barra de sesion: dentro de sesion y (la barra previa no estaba en sesion, o era otro dia)
    is_first = in_session_series & (~prev_in_session | (prev_date != dates_series))
    # ultima barra de sesion: dentro de sesion y (la barra siguiente no esta en sesion, o es otro dia)
    is_last = in_session_series & (~next_in_session | (next_date != dates_series))

    return in_session_series, is_first, is_last


def indicators(df, sesion_ini, sesion_fin, atr_n, k_calma):
    in_session, is_first, is_last = _compute_session_flags(df, sesion_ini, sesion_fin)
    dates = df.index.normalize()

    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    # rango verdadero acumulado dentro de cada sesion (solo con barras ya cerradas de esa sesion)
    session_id = pd.Series(dates.astype(str), index=df.index)
    session_id = session_id.where(in_session, other=np.nan)
    session_id_ffill = session_id.ffill()

    tr_masked = true_range.where(in_session, other=0.0)
    session_tr_cum = tr_masked.groupby(session_id_ffill).cumsum()

    # valor final del rango verdadero de la sesion, disponible desde la ultima barra en adelante
    session_range_at_close = session_tr_cum.where(is_last, other=np.nan).ffill()
    # se referencia a la sesion anterior a la actual (ya cerrada), nunca a la que esta en curso
    prev_session_range = session_range_at_close.shift(1)

    # historial de rangos de sesiones cerradas (uno por sesion), para la media movil
    closed_ranges = session_tr_cum.where(is_last, other=np.nan)
    # forward-fill del ULTIMO rango cerrado conocido hasta el momento (sin usar el futuro)
    last_closed_range = closed_ranges.ffill().shift(1)

    # media movil de las ultimas atr_n sesiones cerradas: se calcula solo sobre los valores
    # que cambian en cada cierre de sesion (una observacion por sesion), usando datos pasados
    range_per_session = closed_ranges.dropna()
    avg_range_per_session = range_per_session.rolling(atr_n, min_periods=atr_n).mean()
    avg_range_full = avg_range_per_session.reindex(df.index).ffill().shift(1)

    calma_ratio = last_closed_range / avg_range_full

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["is_first_bar"] = is_first.astype(float)
    out["is_last_bar"] = is_last.astype(float)
    out["last_closed_session_range"] = last_closed_range
    out["avg_session_range"] = avg_range_full
    out["calma_ratio"] = calma_ratio
    return out


def generate_signals(df, sesion_ini, sesion_fin, atr_n, k_calma):
    ind = indicators(df, sesion_ini, sesion_fin, atr_n, k_calma)
    in_session, is_first, is_last = _compute_session_flags(df, sesion_ini, sesion_fin)

    calma_ok = ind["calma_ratio"] < k_calma

    entries = is_last & calma_ok.fillna(False)
    exits = is_first

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits