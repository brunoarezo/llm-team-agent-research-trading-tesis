import pandas as pd
import numpy as np

# Hora fija (UTC) de apertura de la sesión europea, usada como ancla del
# retorno acumulado de sesión. No es un parámetro libre: es una convención
# de mercado (apertura de Londres/Europa) y no se optimiza.
EUROPE_OPEN_HOUR = 7

PARAM_SPACE = {
    "h_ini": (6, 18, "int"),      # inicio de la ventana Londres-NY (UTC), centrado en 12
    "w": (2, 8, "int"),           # ancho de la ventana en horas, centrado en ~4-5
    "m": (5, 30, "int"),          # nº de barras para mínimo previo y media móvil
    "q": (0.2, 3.0, "float"),     # múltiplo de ATR(24) exigido al retorno de sesión
    "hold_bars": (2, 15, "int"),  # nº máximo de barras en posición
}


def _session_open(df):
    """Precio de apertura de la sesión europea, propagado hacia adelante
    solo dentro del mismo día y solo desde que esa barra ya cerró.
    Antes de esa hora, NaN (la sesión aún no está materializada)."""
    hour = df.index.hour
    marker = df["open"].where(hour == EUROPE_OPEN_HOUR)
    session_open = marker.groupby(df.index.normalize()).ffill()
    return session_open


def indicators(df, h_ini, w, m, q, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr24 = tr.rolling(window=24, min_periods=24).mean()

    rolling_min_prev = low.rolling(window=m, min_periods=m).min().shift(1)
    ma_m = close.rolling(window=m, min_periods=m).mean()

    session_open = _session_open(df)
    session_return = (close - session_open) / session_open

    hour = pd.Series(df.index.hour, index=df.index)
    in_window = ((hour - h_ini) % 24) < w

    out = pd.DataFrame(
        {
            "atr24": atr24,
            "rolling_min_prev": rolling_min_prev,
            "ma_m": ma_m,
            "session_open": session_open,
            "session_return": session_return,
            "in_window": in_window.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, h_ini, w, m, q, hold_bars):
    ind = indicators(df, h_ini, w, m, q, hold_bars)
    close = df["close"]

    hour = pd.Series(df.index.hour, index=df.index)
    in_window = ((hour - h_ini) % 24) < w

    cond_break = close < ind["rolling_min_prev"]
    cond_atr = (ind["session_open"] - close) > (q * ind["atr24"])
    cond_ready = ind["session_open"].notna() & ind["atr24"].notna() & ind["rolling_min_prev"].notna()

    raw_entry = (cond_break & cond_atr & in_window & cond_ready).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    ma_vals = ind["ma_m"].to_numpy()
    in_window_vals = in_window.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    entry_i = -1
    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            ma_val = ma_vals[i]
            cond_ma = (not np.isnan(ma_val)) and close_vals[i] > ma_val
            cond_end_window = not in_window_vals[i]
            cond_hold = bars_held >= hold_bars
            if cond_ma or cond_end_window or cond_hold:
                exits[i] = True
                in_position = False
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                entry_i = i

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)