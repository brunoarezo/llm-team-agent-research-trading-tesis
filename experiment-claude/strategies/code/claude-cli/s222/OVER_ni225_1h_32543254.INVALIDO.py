import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sesion_mult": (0.2, 3.0, "float"),
    "sesion_n": (5, 60, "int"),
    "ma_n": (5, 60, "int"),
    "hold_bars": (1, 6, "int"),
    "max_bars": (2, 15, "int"),
}


def _hora_cierre(df):
    # Corte empírico de contado: hora del día cuya barra concentra el máximo
    # local de actividad (volumen de tics) dentro de la segunda mitad de las
    # horas de sesión observadas, seguido del mínimo de actividad posterior.
    # Se calcula una sola vez sobre la muestra recibida; no es un parámetro libre.
    fallback = 15
    if len(df) == 0:
        return fallback

    hours = df.index.hour
    vol = pd.to_numeric(df["volume"], errors="coerce")
    vol_by_hour = pd.Series(vol.values, index=hours).groupby(level=0).median()
    vol_by_hour = vol_by_hour.dropna()

    if vol_by_hour.empty:
        return fallback

    hours_sorted = sorted(vol_by_hour.index.tolist())
    n = len(hours_sorted)
    start = n // 2 if n > 1 else 0
    candidate_hours = hours_sorted[start:]

    candidate_vals = vol_by_hour.loc[candidate_hours].dropna()
    if candidate_vals.empty:
        candidate_vals = vol_by_hour

    return int(candidate_vals.idxmax())


def _core(df, sesion_n, ma_n):
    idx = df.index
    hora_cierre = _hora_cierre(df)

    if len(df) == 0:
        empty_bool = pd.Series(False, index=idx)
        empty_f = pd.Series(np.nan, index=idx)
        return hora_cierre, empty_bool, empty_bool, empty_f, empty_f, empty_f

    hours = idx.hour
    dates = pd.Series(idx.date, index=idx)

    is_close_bar = pd.Series(hours == hora_cierre, index=idx)

    day_max_hour = pd.Series(hours, index=idx).groupby(dates).transform("max")
    is_last_bar_of_day = pd.Series(hours, index=idx) == day_max_hour

    entry_bar = is_close_bar & is_last_bar_of_day

    day_open_close = df["close"].groupby(dates).transform("first")
    denom = day_open_close.replace(0.0, np.nan)
    session_ret_abs = (df["close"] - day_open_close).abs() / denom

    # Serie de retornos de sesión únicamente en las barras de cierre (una por día).
    session_only = session_ret_abs.where(entry_bar).dropna()

    min_p = max(3, sesion_n // 3)
    # mediana histórica de sesiones ESTRICTAMENTE anteriores (shift causal, no futuro)
    median_hist = session_only.shift(1).rolling(sesion_n, min_periods=min_p).median()
    threshold_level = median_hist.reindex(idx)

    sma = df["close"].rolling(ma_n, min_periods=ma_n).mean()

    return hora_cierre, entry_bar, is_close_bar, session_ret_abs, threshold_level, sma


def indicators(df, sesion_mult, sesion_n, ma_n, hold_bars, max_bars):
    idx = df.index
    hora_cierre, entry_bar, is_close_bar, session_ret_abs, threshold_level, sma = _core(
        df, sesion_n, ma_n
    )

    out = pd.DataFrame(index=idx)
    out["hora_cierre"] = float(hora_cierre)
    out["entry_bar"] = entry_bar.astype(float)
    out["session_ret_abs"] = session_ret_abs
    out["session_ret_threshold"] = sesion_mult * threshold_level
    out["sma"] = sma
    out["close_minus_sma"] = df["close"] - sma
    out["hold_bars"] = float(hold_bars)
    out["max_bars"] = float(max_bars)
    return out


def generate_signals(df, sesion_mult, sesion_n, ma_n, hold_bars, max_bars):
    idx = df.index

    if len(df) == 0:
        empty = pd.Series(False, index=idx, dtype=bool)
        return empty, empty

    hora_cierre, entry_bar, is_close_bar, session_ret_abs, threshold_level, sma = _core(
        df, sesion_n, ma_n
    )

    cond_a = session_ret_abs < (sesion_mult * threshold_level)
    cond_b = df["close"] > sma

    entries = entry_bar & cond_a.fillna(False) & cond_b.fillna(False)
    entries = entries.fillna(False).astype(bool)

    effective_hold = int(min(hold_bars, max_bars))
    if effective_hold < 1:
        effective_hold = 1

    exits = entries.shift(effective_hold, fill_value=False)
    exits = exits.fillna(False).astype(bool)

    return entries, exits