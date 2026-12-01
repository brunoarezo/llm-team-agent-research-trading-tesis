import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (0, 23, "int"),
    "session_length": (3, 8, "int"),
    "range_mult": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, close_hour, session_length, range_mult, atr_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # True Range / ATR sobre barras ya cerradas (sin usar la barra actual como futuro)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Rango de la sesión japonesa: max(high)-min(low) sobre las últimas
    # `session_length` barras (ventana trasera, terminando en la barra actual ya cerrada)
    session_high = high.rolling(window=session_length, min_periods=session_length).max()
    session_low = low.rolling(window=session_length, min_periods=session_length).min()
    session_range = session_high - session_low

    atr_safe = atr.replace(0.0, np.nan)
    range_ratio = session_range / atr_safe

    hour = pd.Series(df.index.hour, index=df.index)
    session_open_hour = (close_hour - session_length + 1) % 24

    is_session_close = (hour == close_hour).astype(float)
    is_session_open = (hour == session_open_hour).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "session_high": session_high,
            "session_low": session_low,
            "session_range": session_range,
            "range_ratio": range_ratio,
            "is_session_close": is_session_close,
            "is_session_open": is_session_open,
        },
        index=df.index,
    )
    return out


def generate_signals(df, close_hour, session_length, range_mult, atr_n, hold_max):
    ind = indicators(df, close_hour, session_length, range_mult, atr_n, hold_max)

    is_session_close = ind["is_session_close"] == 1.0
    is_session_open = ind["is_session_open"] == 1.0
    range_ratio = ind["range_ratio"]

    # Entrada: cierre de la última barra de la sesión japonesa ya cerrada,
    # solo si esa sesión tuvo rango contenido frente al ATR (sin evento de riesgo abierto)
    contained_range = range_ratio < range_mult
    entries = (is_session_close & contained_range).fillna(False)

    # Salida "natural": cierre de la primera barra de 1h de la siguiente sesión japonesa
    exit_reopen = is_session_open.fillna(False)

    # Salvaguarda: si por alguna razón no llegó la barra de reapertura,
    # forzar salida a las hold_max barras desde la última entrada
    idx = np.arange(len(df))
    entry_idx_arr = np.where(entries.to_numpy(), idx, np.nan)
    entry_idx_series = pd.Series(entry_idx_arr, index=df.index).ffill()
    bars_since_entry = idx - entry_idx_series.to_numpy()
    has_open_entry = entry_idx_series.notna().to_numpy()
    exit_time_based = has_open_entry & (bars_since_entry >= hold_max)
    exit_time_based = pd.Series(exit_time_based, index=df.index)

    exits = (exit_reopen | exit_time_based).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits