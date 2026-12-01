import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (-0.015, 0.015, "float"),
    "k_rango": (0.5, 3.0, "float"),
    "atr_period": (5, 30, "int"),
    "hold_bars": (1, 3, "int"),
}

# Estructura fija de la sesión regular (7 barras de 1h por sesión).
_BARS_PER_SESSION = 7


def _session_frame(df):
    """Construye, sin modificar df, todas las series causales necesarias."""
    date_norm = df.index.normalize()
    date_key = pd.Series(date_norm, index=df.index)

    # Posición dentro de la sesión (0 = apertura, 6 = último tramo regular).
    position = date_key.groupby(date_key).cumcount()
    position.index = df.index

    is_first_bar = position == 0
    is_last_bar = position == (_BARS_PER_SESSION - 1)

    # Apertura de la primera barra de la sesión, propagada de forma causal
    # (el valor "first" ya ocurrió en el momento en que se conoce y no cambia).
    session_open = df["open"].groupby(date_key).transform("first")

    # Máximo/mínimo acumulado dentro de la sesión (causal, sin mirar al futuro).
    session_high_cum = df["high"].groupby(date_key).cummax()
    session_low_cum = df["low"].groupby(date_key).cummin()

    session_return = (df["close"] - session_open) / session_open
    session_range = session_high_cum - session_low_cum

    return date_key, position, is_first_bar, is_last_bar, session_return, session_range


def _daily_atr(df, atr_period):
    """ATR(14) diario calculado con OHLC diario agregado a partir de las barras 1h,
    usando solo información de sesiones ya cerradas (shift(1) hacia atrás)."""
    daily = df.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    # Se usa el ATR conocido hasta el cierre de la sesión ANTERIOR (evita
    # mezclar el rango de la sesión actual dentro de su propio filtro).
    atr_prev = atr.shift(1)
    return atr_prev


def indicators(df, umbral_ret, k_rango, atr_period, hold_bars):
    date_key, position, is_first_bar, is_last_bar, session_return, session_range = _session_frame(df)

    atr_prev_daily = _daily_atr(df, atr_period)
    atr_daily_intraday = date_key.map(atr_prev_daily)

    range_atr_ratio = session_range / atr_daily_intraday

    out = pd.DataFrame(index=df.index)
    out["position_in_session"] = position.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["session_return"] = session_return
    out["session_range"] = session_range
    out["atr_daily_prev"] = atr_daily_intraday
    out["range_atr_ratio"] = range_atr_ratio
    return out


def generate_signals(df, umbral_ret, k_rango, atr_period, hold_bars):
    date_key, position, is_first_bar, is_last_bar, session_return, session_range = _session_frame(df)

    atr_prev_daily = _daily_atr(df, atr_period)
    atr_daily_intraday = date_key.map(atr_prev_daily)
    range_atr_ratio = session_range / atr_daily_intraday

    entries = (
        is_last_bar
        & (session_return < umbral_ret)
        & (range_atr_ratio <= k_rango)
    )
    entries = entries.fillna(False)

    # Marca por sesión (día) si esa sesión generó una entrada en su última barra.
    entry_by_session = entries.groupby(date_key).max()
    # Se traslada un día hacia adelante: en la sesión D se sabe si la sesión
    # D-1 (ya cerrada) disparó la entrada (causal, shift hacia atrás en el tiempo).
    prev_session_entered_daily = entry_by_session.shift(1)
    prev_session_entered_intraday = date_key.map(prev_session_entered_daily).fillna(False)

    exit_position = hold_bars - 1
    exits = (position == exit_position) & prev_session_entered_intraday
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits