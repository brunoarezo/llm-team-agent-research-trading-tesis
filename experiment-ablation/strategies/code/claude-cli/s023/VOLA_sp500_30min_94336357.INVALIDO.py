import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "gap_threshold": (0.2, 1.5, "float"),
}

# Constantes estructurales de la sesión de efectivo de EE.UU. (no son parámetros
# libres: son hechos del calendario de mercado, no algo que se optimice).
_FIRST_BAR_MIN = 13 * 60 + 30   # 13:30 UTC -> primera barra de 30min de la sesión
_SECOND_BAR_MIN = 14 * 60       # 14:00 UTC -> segunda barra de la sesión
_LAST_BAR_MIN = 19 * 60 + 30    # 19:30 UTC -> última barra antes del cierre (20:00 UTC)


def _minute_of_day(index):
    return index.hour * 60 + index.minute


def _broadcast(day_series, day_index, full_index):
    """Difunde una serie indexada por día (única) hacia el índice intradía
    completo (con muchas filas por día) sin usar reindex sobre un eje con
    etiquetas duplicadas: el ORIGEN (day_series) se fuerza a índice único
    antes de reindexar; el DESTINO (day_index) puede tener duplicados sin
    problema porque reindex solo exige unicidad en el objeto que la invoca."""
    clean = day_series[~day_series.index.duplicated(keep="first")]
    out = clean.reindex(day_index)
    out.index = full_index
    return out


def _session_daily_frames(df, atr_period):
    minute = _minute_of_day(df.index)
    day = df.index.normalize()

    session_mask = (minute >= _FIRST_BAR_MIN) & (minute <= _LAST_BAR_MIN)
    first_bar_mask = minute == _FIRST_BAR_MIN

    # Agregados diarios construidos SOLO con barras de la sesión de efectivo,
    # vía groupby -> el índice resultante es único por construcción.
    daily_high = df["high"].where(session_mask).groupby(day).max()
    daily_low = df["low"].where(session_mask).groupby(day).min()
    daily_close = df["close"].where(session_mask).groupby(day).last()

    first_bar_open = df["open"].where(first_bar_mask).groupby(day).first()
    first_bar_low = df["low"].where(first_bar_mask).groupby(day).first()

    prev_close = daily_close.shift(1)  # cierre de la sesión anterior (ya conocido)

    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_known = atr.shift(1)  # ATR calculado solo con días ANTERIORES a hoy

    gap = (first_bar_open - prev_close) / atr_known

    return {
        "day": day,
        "session_mask": session_mask,
        "gap": gap,
        "atr": atr_known,
        "first_bar_open": first_bar_open,
        "first_bar_low": first_bar_low,
        "prev_close": prev_close,
    }


def indicators(df, atr_period, gap_threshold):
    frames = _session_daily_frames(df, atr_period)
    day = frames["day"]
    idx = df.index

    out = pd.DataFrame(index=idx)
    out["gap"] = _broadcast(frames["gap"], day, idx)
    out["atr"] = _broadcast(frames["atr"], day, idx)
    out["first_bar_open"] = _broadcast(frames["first_bar_open"], day, idx)
    out["first_bar_low"] = _broadcast(frames["first_bar_low"], day, idx)
    out["prev_session_close"] = _broadcast(frames["prev_close"], day, idx)
    # umbral expuesto como valor continuo constante, útil para depurar el gap vs el umbral
    out["gap_threshold"] = float(gap_threshold)
    return out


def generate_signals(df, atr_period, gap_threshold):
    frames = _session_daily_frames(df, atr_period)
    ind = indicators(df, atr_period, gap_threshold)

    minute = _minute_of_day(df.index)
    session_mask = frames["session_mask"]
    second_bar_mask = minute == _SECOND_BAR_MIN
    last_bar_mask = minute == _LAST_BAR_MIN

    gap = ind["gap"]
    first_bar_low = ind["first_bar_low"]

    entries = (
        second_bar_mask
        & (gap < -gap_threshold)
        & (df["close"] > first_bar_low)
    )

    invalidation = session_mask & (df["low"] < first_bar_low)
    exits = session_mask & (invalidation | last_bar_mask)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits