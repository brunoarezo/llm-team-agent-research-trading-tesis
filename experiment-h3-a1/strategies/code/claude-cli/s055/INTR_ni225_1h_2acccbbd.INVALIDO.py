import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "gap_atr_mult": (0.1, 0.7, "float"),
    "vol_mult": (0.7, 1.7, "float"),
    "vol_lookback": (10, 30, "int"),
}

# Estructura horaria de la sesión de Tokio (fija, no económica -> no es
# parámetro libre). Apertura ~00:00 UTC, cierre ~06:00 UTC (9:00-15:00 JST,
# Japón no tiene horario de verano).
SESSION_OPEN_HOUR = 0
SESSION_CLOSE_HOUR = 6  # la sesión termina AL EMPEZAR esta hora


def _daily_atr(df, atr_period):
    """ATR(atr_period) calculado sobre barras diarias completas y desplazado
    un día, de modo que el valor asignado al día D solo usa información de
    días < D (sin fuga hacia el futuro)."""
    daily = df.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna(subset=["open", "high", "low", "close"])
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean().shift(1)
    return atr_daily.reindex(df.index, method="ffill")


def indicators(df, atr_period, gap_atr_mult, vol_mult, vol_lookback):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    day_of = pd.Series(idx.normalize(), index=idx)

    is_session_open_bar = hour == SESSION_OPEN_HOUR
    is_session_close_bar = hour == (SESSION_CLOSE_HOUR - 1) % 24
    is_second_bar = is_session_open_bar.shift(1, fill_value=False)

    # Precio de apertura de la sesión, propagado hacia adelante durante toda
    # la sesión (hasta que empieza la siguiente).
    session_open_price = df["open"].where(is_session_open_bar).ffill()

    # Cierre de la última barra de la sesión ANTERIOR (~06:00 UTC del día
    # previo), propagado hacia adelante hasta que se registre el próximo
    # cierre de sesión.
    session_close_price = df["close"].where(is_session_close_bar).ffill()

    # Hueco de apertura: solo se calcula en la barra de apertura (usando el
    # cierre de sesión anterior, ya conocido) y se mantiene constante durante
    # el resto de la sesión.
    gap_at_open = (df["open"] - session_close_price).where(is_session_open_bar)
    gap = gap_at_open.ffill()

    atr_daily = _daily_atr(df, atr_period)
    gap_threshold = gap_atr_mult * atr_daily

    # Volumen acumulado de las dos primeras barras de cada sesión, agregado
    # por día (evita ventanas rolling "diluidas" por las horas sin dato
    # relevante) y comparado contra la mediana de las `vol_lookback`
    # sesiones ANTERIORES (excluida la sesión actual -> shift(1)).
    two_bar_volume = df["volume"] + df["volume"].shift(1)
    vol_at_second_bar = two_bar_volume[is_second_bar]
    daily_2bar_vol = vol_at_second_bar.copy()
    daily_2bar_vol.index = daily_2bar_vol.index.normalize()
    daily_2bar_vol = daily_2bar_vol[~daily_2bar_vol.index.duplicated(keep="last")]
    min_p = max(3, vol_lookback // 4)
    vol_median_daily = (
        daily_2bar_vol.rolling(vol_lookback, min_periods=min_p).median().shift(1)
    )
    vol_median = day_of.map(vol_median_daily)
    vol_threshold = vol_mult * vol_median

    out = pd.DataFrame(index=idx)
    out["session_open_price"] = session_open_price
    out["session_close_price"] = session_close_price
    out["gap"] = gap
    out["atr_daily"] = atr_daily
    out["gap_threshold"] = gap_threshold
    out["two_bar_volume"] = two_bar_volume
    out["vol_median_2bar"] = vol_median
    out["vol_threshold"] = vol_threshold
    out["is_session_open_bar"] = is_session_open_bar
    out["is_second_bar"] = is_second_bar
    out["is_session_close_bar"] = is_session_close_bar
    return out


def generate_signals(df, atr_period, gap_atr_mult, vol_mult, vol_lookback):
    ind = indicators(df, atr_period, gap_atr_mult, vol_mult, vol_lookback)

    is_second_bar = ind["is_second_bar"]
    is_session_close_bar = ind["is_session_close_bar"]
    session_open_price = ind["session_open_price"]
    gap = ind["gap"]
    gap_threshold = ind["gap_threshold"]
    two_bar_volume = ind["two_bar_volume"]
    vol_threshold = ind["vol_threshold"]

    entries = (
        is_second_bar
        & (gap > 0)
        & (gap > gap_threshold)
        & (df["close"] > session_open_price)
        & (two_bar_volume > vol_threshold)
    ).fillna(False).astype(bool)

    gap_filled = df["close"] < session_open_price
    exits = (is_session_close_bar | gap_filled).fillna(False).astype(bool)

    return entries, exits