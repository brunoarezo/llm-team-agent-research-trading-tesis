import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars_close": (2, 8, "int"),
    "vol_lookback": (10, 60, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "max_hold_bars": (12, 48, "int"),
}


def _session_close_return(df, n_bars_close):
    # Retorno acumulado de las últimas n_bars_close barras (incluye la barra actual).
    return df["close"] / df["close"].shift(n_bars_close) - 1.0


def indicators(df, n_bars_close, vol_lookback, k_sigma, max_hold_bars):
    close_ret = _session_close_return(df, n_bars_close)

    # Volatilidad reciente de ese mismo tipo de retorno (ventana móvil, sin mirar al futuro).
    roll_std = close_ret.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    threshold = -k_sigma * roll_std

    # Marca de última barra de la sesión de contado de EE.UU. (1h): se asume
    # sesión NYSE 09:30-16:00 -> última barra horaria con hora == 15 (bloque 15:00-16:00).
    hour = df.index.hour
    is_session_close = pd.Series(hour == 15, index=df.index)

    # Marca de primera barra de la sesión siguiente (bloque 09:00-10:00, hora == 9).
    is_session_open = pd.Series(hour == 9, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["close_ret"] = close_ret
    out["roll_std"] = roll_std
    out["threshold"] = threshold
    out["is_session_close"] = is_session_close.astype(float)
    out["is_session_open"] = is_session_open.astype(float)
    return out


def generate_signals(df, n_bars_close, vol_lookback, k_sigma, max_hold_bars):
    ind = indicators(df, n_bars_close, vol_lookback, k_sigma, max_hold_bars)

    close_ret = ind["close_ret"]
    threshold = ind["threshold"]
    is_session_close = ind["is_session_close"].astype(bool)
    is_session_open = ind["is_session_open"].astype(bool)

    weak_close = (close_ret < 0) & (close_ret < threshold)
    entries = is_session_close & weak_close & threshold.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    open_idx = np.flatnonzero(is_session_open.to_numpy())

    for idx in entry_idx:
        # Salida natural: primera barra de apertura de sesión estrictamente
        # posterior a la entrada.
        pos = np.searchsorted(open_idx, idx, side="right")
        natural_exit = open_idx[pos] if pos < len(open_idx) else None

        # Salida forzosa por máximo de barras (festivo/hueco de datos).
        forced_exit = idx + max_hold_bars
        if forced_exit >= n:
            forced_exit = None

        candidates = [c for c in (natural_exit, forced_exit) if c is not None]
        if candidates:
            exit_idx = min(candidates)
            exits.iloc[exit_idx] = True

    return entries, exits