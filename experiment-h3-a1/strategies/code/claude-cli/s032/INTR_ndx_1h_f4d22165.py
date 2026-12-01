import numpy as np
import pandas as pd

PARAM_SPACE = {
    "close_frac": (0.3, 0.9, "float"),
    "umbral_sesion": (0.0, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_max": (4, 48, "int"),
    "session_end_hour": (10, 22, "int"),
}

# Duracion aproximada, en barras horarias, de la sesion de contado (cierre - apertura).
# No es un parametro libre: es una relacion estructural fija usada para ubicar la barra
# de apertura de contado a partir de la barra de cierre de contado.
_SESSION_LENGTH_HOURS = 7


def indicators(df, close_frac, umbral_sesion, n_atr, hold_max, session_end_hour):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    bar_range = high - low
    safe_range = bar_range.where(bar_range > 0)
    close_position = ((close - low) / safe_range).fillna(0.5)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    session_open_hour = (session_end_hour - _SESSION_LENGTH_HOURS) % 24
    date_key = df.index.normalize()
    session_open_mark = close.where(df.index.hour == session_open_hour)
    session_open_close = session_open_mark.groupby(date_key).ffill()

    session_return = close - session_open_close

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["close_position"] = close_position
    out["atr"] = atr
    out["session_open_close"] = session_open_close
    out["session_return"] = session_return
    return out


def generate_signals(df, close_frac, umbral_sesion, n_atr, hold_max, session_end_hour):
    ind = indicators(df, close_frac, umbral_sesion, n_atr, hold_max, session_end_hour)

    session_open_hour = (session_end_hour - _SESSION_LENGTH_HOURS) % 24
    is_close_bar = df.index.hour == session_end_hour
    is_open_bar = df.index.hour == session_open_hour

    firm_close = ind["close_position"] > close_frac
    session_ok = ind["session_return"] > (-umbral_sesion * ind["atr"])

    entries = (is_close_bar & firm_close & session_ok).fillna(False).astype(bool)

    n = len(df)
    entry_pos = pd.Series(
        np.where(entries.values, np.arange(n), np.nan), index=df.index
    ).ffill()
    bars_since_entry = np.arange(n) - entry_pos.values
    hold_exit = pd.Series(bars_since_entry >= hold_max, index=df.index) & entry_pos.notna()

    exits = (pd.Series(is_open_bar, index=df.index) | hold_exit).fillna(False).astype(bool)

    return entries, exits