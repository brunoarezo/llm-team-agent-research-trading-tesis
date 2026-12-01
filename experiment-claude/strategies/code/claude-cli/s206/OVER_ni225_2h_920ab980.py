import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (0.5, 4.0, "float"),          # umbral de retorno diurno vs volatilidad de sesiones previas
    "n": (5, 60, "int"),               # nº de sesiones diarias completas usadas para la volatilidad
    "range_frac": (0.5, 0.95, "float"),# posición máxima del cierre dentro de su rango (evita impulso agotado)
    "hold_max": (1, 10, "int"),        # nº máximo de barras de 2h en cartera antes de salida forzada
}


def _session_components(df, n, hold_max):
    """
    Construye, de forma estrictamente causal, todas las series intermedias
    necesarias: detección de arranque de sesión (gap), aprendizaje de la
    "hora de cierre" habitual, retorno diurno acumulado y volatilidad de
    sesiones previas ya completadas.

    Ninguna operación mira hacia adelante: solo se usan valores de la barra
    actual y de barras estrictamente anteriores (shift(1), ffill, expanding,
    rolling hacia atrás, groupby(...).ffill()).
    """
    idx = pd.DatetimeIndex(df.index)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    n_bars = len(df)
    pos = np.arange(n_bars)

    # --- 1) Detección causal de "arranque de sesión" (gran salto temporal
    #     respecto a la barra anterior). Solo usa t y t-1, nunca t+1.
    ts = pd.Series(idx, index=df.index)
    gap_hours = ts.diff().dt.total_seconds() / 3600.0
    nominal_gap = gap_hours.expanding(min_periods=3).median().fillna(2.0)
    is_session_start = (gap_hours > 1.75 * nominal_gap) & gap_hours.notna()

    # --- 2) Aprendizaje causal de la "hora de cierre" habitual: solo se usa
    #     una vez confirmada por transiciones PASADAS (nunca la propia
    #     transición futura de la barra evaluada).
    hours = pd.Series(idx.hour, index=df.index).astype(float)
    prev_hour = hours.shift(1)
    closing_hour_evidence = prev_hour.where(is_session_start)
    known_closing_hour = closing_hour_evidence.ffill()
    known_closing_hour_prior = known_closing_hour.shift(1)
    is_closing_hour = (hours == known_closing_hour_prior).fillna(False)

    # --- 3) Retorno de la sesión diurna en curso, medido de cierre previo
    #     (ya materializado y conocido) al cierre actual de la barra.
    prev_close_at_start = close.shift(1).where(is_session_start)
    prev_day_close = prev_close_at_start.ffill()
    day_return = close / prev_day_close - 1.0

    # --- 4) Volatilidad de los retornos diarios de las últimas n sesiones
    #     YA COMPLETADAS (nunca incluye la sesión en curso).
    date_arr = idx.normalize()
    daily_close = close.groupby(date_arr).last()
    daily_ret = daily_close.pct_change()
    min_p = max(3, n // 2)
    daily_vol = daily_ret.rolling(n, min_periods=min_p).std()
    daily_vol_lagged = daily_vol.shift(1)  # solo sesiones anteriores a la de hoy
    vol_n = pd.Series(date_arr, index=df.index).map(daily_vol_lagged)

    # --- 5) Posición del cierre dentro de su propio rango (solo barra actual).
    rng = (high - low).replace(0.0, np.nan)
    range_pos = ((close - low) / rng).fillna(0.5)

    # --- 6) Barras transcurridas desde la última entrada dentro del
    #     segmento actual (reinicia en cada arranque de sesión confirmado),
    #     usada solo para la salida forzada por tiempo.
    segment_id = is_session_start.cumsum()

    return {
        "close": close, "high": high, "low": low,
        "gap_hours": gap_hours,
        "is_session_start": is_session_start,
        "is_closing_hour": is_closing_hour,
        "day_return": day_return,
        "vol_n": vol_n,
        "range_pos": range_pos,
        "segment_id": segment_id,
        "pos": pos,
    }


def indicators(df, k, n, range_frac, hold_max):
    c = _session_components(df, n, hold_max)

    out = pd.DataFrame(index=df.index)
    out["day_return"] = c["day_return"]
    out["vol_n"] = c["vol_n"]
    out["threshold"] = k * c["vol_n"]
    out["range_pos"] = c["range_pos"]
    out["is_session_start"] = c["is_session_start"].astype(float)
    out["is_closing_hour"] = c["is_closing_hour"].astype(float)
    out["gap_hours"] = c["gap_hours"]
    return out


def generate_signals(df, k, n, range_frac, hold_max):
    c = _session_components(df, n, hold_max)

    day_return = c["day_return"]
    vol_n = c["vol_n"]
    range_pos = c["range_pos"]
    is_closing_hour = c["is_closing_hour"]
    is_session_start = c["is_session_start"]
    segment_id = c["segment_id"]
    pos = c["pos"]

    cond_magnitude = day_return.abs() < (k * vol_n)
    cond_not_extreme = range_pos < range_frac
    valid = vol_n.notna() & day_return.notna()

    entries = (is_closing_hour & cond_magnitude & cond_not_extreme & valid).fillna(False)

    # Salida normal: primera barra de 2h de la sesión siguiente.
    # Salida forzada por tiempo: si no llega esa barra en hold_max barras
    # dentro del mismo segmento (acotado por el último arranque de sesión),
    # se cierra en la siguiente barra disponible.
    entry_pos_or_nan = pd.Series(np.where(entries.values, pos, np.nan), index=df.index)
    last_entry_pos = entry_pos_or_nan.groupby(segment_id).ffill()
    bars_since_entry = pos - last_entry_pos.values
    forced_exit = pd.Series(
        (bars_since_entry >= hold_max) & last_entry_pos.notna().values,
        index=df.index,
    )

    exits = (is_session_start | forced_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits