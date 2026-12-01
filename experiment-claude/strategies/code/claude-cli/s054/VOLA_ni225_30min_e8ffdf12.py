import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Ruptura del rango nocturno del Ni225: la sesión de contado en Tokio abre
# tras horas de CFD ilíquido. Si el contado rompe al alza el rango nocturno
# comprimido, el flujo institucional forzado (rebalanceos, coberturas) tiende
# a seguir empujando el precio durante la primera parte de la sesión.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "k": (0.05, 0.40, "float"),                 # múltiplo de ATR sobre el máximo nocturno para confirmar ruptura
    "max_range_atr_ratio": (0.4, 1.4, "float"),  # amplitud máx. del rango nocturno / ATR(20) diario, filtro de compresión
    "atr_period": (10, 30, "int"),               # ventana del ATR diario
    "night_window_bars": (2, 8, "int"),          # nº de barras de 30min (terminando a medianoche UTC) que forman el rango nocturno
    "session_bars": (6, 20, "int"),               # duración de la sesión de contado en barras de 30min (define cierre forzado)
}


def _daily_atr_known(df, atr_period):
    """ATR(atr_period) diario, disponible únicamente con información de días
    ANTERIORES al día en curso (shift(1) tras el rolling), para poder
    proyectarlo sin fuga de información sobre las barras intradía de hoy."""
    daily = df.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna(how="all")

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
    # atr_known[D] solo usa información hasta el día D-1 (inclusive)
    return atr.shift(1)


def _night_range(df, night_window_bars):
    """Máximo y mínimo de las últimas `night_window_bars` barras de 30min
    ANTES de medianoche UTC de cada día calendario D-1. Ese rango solo
    contiene barras estrictamente anteriores a la apertura del contado del
    día D (00:00 UTC), así que puede proyectarse sobre todas las barras del
    día D sin usar ninguna información futura."""
    minutes = df.index.hour * 60 + df.index.minute
    night_cut = 1440 - night_window_bars * 30
    night_mask = minutes >= night_cut

    day_key = df.index.normalize()
    night_high_by_day = df["high"].where(night_mask).groupby(day_key).max()
    night_low_by_day = df["low"].where(night_mask).groupby(day_key).min()

    # el rango nocturno formado durante el día calendario D-1 aplica a la
    # sesión de contado del día D = (D-1) + 1
    applies_to_day = night_high_by_day.index + pd.Timedelta(days=1)
    night_high_map = pd.Series(night_high_by_day.to_numpy(), index=applies_to_day)
    night_low_map = pd.Series(night_low_by_day.to_numpy(), index=applies_to_day)
    night_high_map = night_high_map[~night_high_map.index.duplicated(keep="last")]
    night_low_map = night_low_map[~night_low_map.index.duplicated(keep="last")]

    return night_high_map, night_low_map, day_key, minutes


def indicators(df, k, max_range_atr_ratio, atr_period, night_window_bars, session_bars):
    atr_known = _daily_atr_known(df, atr_period)
    night_high_map, night_low_map, day_key, minutes = _night_range(df, night_window_bars)

    atr_daily = pd.Series(atr_known.reindex(day_key).to_numpy(), index=df.index)
    night_high = pd.Series(night_high_map.reindex(day_key).to_numpy(), index=df.index)
    night_low = pd.Series(night_low_map.reindex(day_key).to_numpy(), index=df.index)

    night_mid = (night_high + night_low) / 2.0
    night_range = night_high - night_low
    range_atr_ratio = night_range / atr_daily.replace(0.0, np.nan)
    breakout_level = night_high + k * atr_daily
    soft_exit_level = night_mid

    out = pd.DataFrame(index=df.index)
    out["atr_daily"] = atr_daily
    out["night_high"] = night_high
    out["night_low"] = night_low
    out["night_mid"] = night_mid
    out["night_range"] = night_range
    out["range_atr_ratio"] = range_atr_ratio
    out["breakout_level"] = breakout_level
    out["soft_exit_level"] = soft_exit_level
    out["minutes_since_midnight"] = minutes.astype(float)
    return out


def generate_signals(df, k, max_range_atr_ratio, atr_period, night_window_bars, session_bars):
    ind = indicators(df, k, max_range_atr_ratio, atr_period, night_window_bars, session_bars)
    minutes = ind["minutes_since_midnight"]

    session_length_minutes = session_bars * 30
    in_session = (minutes >= 0) & (minutes < session_length_minutes)

    quality_ok = ind["range_atr_ratio"] < max_range_atr_ratio
    breakout_ok = df["close"] > ind["breakout_level"]
    valid_data = ind["night_high"].notna() & ind["night_low"].notna() & ind["atr_daily"].notna()

    raw_trigger = (in_session & quality_ok & breakout_ok & valid_data).fillna(False)

    # solo la PRIMERA barra del día que cumple la condición dispara la entrada
    day_key = df.index.normalize()
    cum_today = raw_trigger.astype(int).groupby(day_key).cumsum()
    already_triggered_before = cum_today - raw_trigger.astype(int)
    entries = raw_trigger & (already_triggered_before == 0)

    exit_time = in_session & (minutes >= (session_bars - 1) * 30)
    exit_soft = in_session & ind["soft_exit_level"].notna() & (df["close"] < ind["soft_exit_level"])

    exits = (exit_time | exit_soft).fillna(False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits