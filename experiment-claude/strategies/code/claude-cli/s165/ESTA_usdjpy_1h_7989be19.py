import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_cierre": (3, 12, "int"),
    "umbral_desplazamiento": (0.15, 1.5, "float"),
    "n_espera": (1, 6, "int"),
    "hold_bars": (4, 30, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}

_ATR_WINDOW = 24          # ventana fija del ATR, definida por la idea, no es un parámetro libre
_GAP_HOURS = 20.0         # umbral de horas para detectar el hueco de cierre de fin de semana
_MAX_REOPEN_SEARCH = 30   # barras máximas hacia delante para hallar la primera con volumen no nulo


def _atr(df):
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    close = df["close"].values.astype(float)
    prev_close = np.empty_like(close)
    prev_close[0] = np.nan
    prev_close[1:] = close[:-1]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    atr = pd.Series(tr, index=df.index).rolling(window=_ATR_WINDOW, min_periods=_ATR_WINDOW).mean()
    return atr


def _gap_hours(df):
    diffs = df.index.to_series().diff().dt.total_seconds() / 3600.0
    return diffs


def _weekly_displacement(df, n_cierre, atr):
    close = df["close"].values.astype(float)
    n = len(df)
    gap_h = _gap_hours(df).values
    gap_mask = gap_h > _GAP_HOURS  # True en la primera barra tras el hueco de fin de semana

    d_norm_at_close = np.full(n, np.nan)
    atr_vals = atr.values
    for i in range(1, n):
        if gap_mask[i]:
            close_idx = i - 1
            j = close_idx - n_cierre
            if j >= 0 and not np.isnan(atr_vals[close_idx]) and atr_vals[close_idx] > 0 and close[j] > 0:
                d = np.log(close[close_idx] / close[j])
                d_norm_at_close[close_idx] = d / (atr_vals[close_idx] / close[close_idx])

    # el valor queda anclado en la barra de cierre del viernes (ya cerrada) y se
    # propaga hacia delante sin usar ninguna información futura
    d_norm_series = pd.Series(d_norm_at_close, index=df.index).ffill()
    return d_norm_series


def indicators(df, n_cierre, umbral_desplazamiento, n_espera, hold_bars, stop_atr):
    atr = _atr(df)
    d_norm_series = _weekly_displacement(df, n_cierre, atr)
    gap_h = _gap_hours(df)

    out = pd.DataFrame(index=df.index)
    out["atr24"] = atr
    out["gap_hours"] = gap_h
    out["d_norm"] = d_norm_series
    return out


def _find_anchor(volume, start, n):
    limit = min(start + _MAX_REOPEN_SEARCH, n)
    for j in range(start, limit):
        if volume[j] > 0:
            return j
    return None


def generate_signals(df, n_cierre, umbral_desplazamiento, n_espera, hold_bars, stop_atr):
    n = len(df)
    close = df["close"].values.astype(float)
    volume = df["volume"].values.astype(float)

    atr = _atr(df)
    atr_vals = atr.values
    gap_h = _gap_hours(df).values
    gap_mask = gap_h > _GAP_HOURS

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    for i in range(1, n):
        if not gap_mask[i]:
            continue

        close_idx = i - 1
        j = close_idx - n_cierre
        if j < 0 or np.isnan(atr_vals[close_idx]) or atr_vals[close_idx] <= 0 or close[j] <= 0:
            continue

        d = np.log(close[close_idx] / close[j])
        d_norm = d / (atr_vals[close_idx] / close[close_idx])
        if d_norm > -umbral_desplazamiento:
            continue

        anchor = _find_anchor(volume, i, n)
        if anchor is None:
            continue

        entry_idx = anchor + n_espera
        if entry_idx >= n or np.isnan(atr_vals[entry_idx]):
            continue

        entries[entry_idx] = True

        entry_price = close[entry_idx]
        stop_level = entry_price - stop_atr * atr_vals[entry_idx]
        exit_idx = min(entry_idx + hold_bars, n - 1)
        for k in range(entry_idx + 1, exit_idx + 1):
            if close[k] <= stop_level:
                exit_idx = k
                break
        exits[exit_idx] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s