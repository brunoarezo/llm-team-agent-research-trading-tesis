import pandas as pd
import numpy as np

PARAM_SPACE = {
    "b": (0.0, 0.5, "float"),
    "k_ancho": (0.5, 2.5, "float"),
    "hold_bars": (2, 20, "int"),
    "lookback_sesiones": (10, 40, "int"),
}

# Estructura horaria fija de la Bolsa de Tokio (hecho de calendario, no
# información de precio): mañana 9:00-12:30, tarde desde 12:30, cierre ~15:00.
_MORNING_START_MIN = 9 * 60
_AFTERNOON_START_MIN = 12 * 60 + 30
_SESSION_CLOSE_MIN = 15 * 60


def _session_masks(df):
    minutes = df.index.hour * 60 + df.index.minute
    is_morning = (minutes >= _MORNING_START_MIN) & (minutes < _AFTERNOON_START_MIN)
    is_afternoon = minutes >= _AFTERNOON_START_MIN
    is_session_close = minutes >= _SESSION_CLOSE_MIN
    day = pd.Series(df.index.normalize(), index=df.index)
    return is_morning, is_afternoon, is_session_close, day


def indicators(df, b, k_ancho, hold_bars, lookback_sesiones):
    is_morning, is_afternoon, is_session_close, day = _session_masks(df)

    morning_high_raw = df["high"].where(is_morning)
    morning_low_raw = df["low"].where(is_morning)

    # Rango de la sesión matinal ya cerrada, replicado solo sobre las barras
    # de la sesión de tarde del mismo día (en las barras de mañana se anula).
    day_high = morning_high_raw.groupby(day).transform("max")
    day_low = morning_low_raw.groupby(day).transform("min")
    range_high = day_high.where(is_afternoon)
    range_low = day_low.where(is_afternoon)
    range_width = range_high - range_low

    # Media del rango matinal de las 'lookback_sesiones' jornadas CERRADAS
    # previas (shift(1) sobre la serie diaria: excluye el propio día).
    daily = (
        pd.DataFrame({"day": day, "m_high": morning_high_raw, "m_low": morning_low_raw})
        .groupby("day")
        .agg(m_high=("m_high", "max"), m_low=("m_low", "min"))
    )
    daily["morning_range"] = daily["m_high"] - daily["m_low"]
    daily["avg_range_prev"] = (
        daily["morning_range"]
        .shift(1)
        .rolling(lookback_sesiones, min_periods=lookback_sesiones)
        .mean()
    )
    avg_range_prev = day.map(daily["avg_range_prev"])

    breakout_threshold = range_high + b * range_width

    out = pd.DataFrame(index=df.index)
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["range_width"] = range_width
    out["avg_range_prev"] = avg_range_prev
    out["breakout_threshold"] = breakout_threshold
    out["is_afternoon"] = is_afternoon.astype(float)
    return out


def generate_signals(df, b, k_ancho, hold_bars, lookback_sesiones):
    is_morning, is_afternoon, is_session_close, day = _session_masks(df)
    ind = indicators(df, b, k_ancho, hold_bars, lookback_sesiones)

    range_high = ind["range_high"]
    range_width = ind["range_width"]
    avg_range_prev = ind["avg_range_prev"]
    threshold = ind["breakout_threshold"]

    # Filtro de amplitud: solo operar si la mañana fue más estrecha que
    # k_ancho veces el promedio de las sesiones matinales previas cerradas.
    eligible_day = range_width < (k_ancho * avg_range_prev)

    raw_breakout = (
        is_afternoon
        & threshold.notna()
        & eligible_day.fillna(False)
        & (df["close"] > threshold)
    )

    # Una sola entrada por día: solo la primera ruptura del día cuenta.
    cum_in_day = raw_breakout.groupby(day).cumsum()
    entries = (raw_breakout & (cum_in_day == 1)).fillna(False).astype(bool)

    # Barras transcurridas desde la última entrada, usando solo el pasado
    # (ffill de un marcador que ya fue emitido, nunca información futura).
    positions = np.arange(len(df))
    entry_marker = pd.Series(np.where(entries.values, positions, np.nan), index=df.index)
    last_entry_pos = entry_marker.ffill()
    bars_since_entry = positions - last_entry_pos

    exit_failed = df["close"] < range_high           # ruptura fallida: vuelve dentro del rango
    exit_hold = bars_since_entry >= hold_bars         # tiempo máximo en la posición
    exit_close = is_session_close                     # cierre de la jornada

    exits = (
        (exit_failed.fillna(False) | exit_hold.fillna(False) | exit_close)
        & last_entry_pos.notna()
    ).fillna(False).astype(bool)

    return entries, exits