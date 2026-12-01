import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sesiones": (10, 60, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "hold_bars": (1, 6, "int"),
    "bars_per_session": (5, 9, "int"),
}


def _session_id(index, bars_per_session):
    # Aproxima el índice de sesión asumiendo barras contiguas e intradía
    # regular: cada bloque consecutivo de bars_per_session filas es una sesión.
    pos = np.arange(len(index))
    return pos // bars_per_session


def indicators(df, n_sesiones, k_sigma, hold_bars, bars_per_session):
    close = df["close"]
    volume = df["volume"]

    sess_id = pd.Series(_session_id(df.index, bars_per_session), index=df.index)

    # Posición dentro de la sesión (0 = apertura, bars_per_session-1 = última barra)
    pos_in_session = pd.Series(
        np.arange(len(df.index)) % bars_per_session, index=df.index
    )

    # Retorno de la barra actual
    bar_return = close.pct_change()

    # Marca de "última barra de la sesión": la barra siguiente inicia nueva sesión
    is_last_bar = pos_in_session == (bars_per_session - 1)
    is_first_bar = pos_in_session == 0

    # Serie de retornos solo en últimas barras de sesión, resto NaN
    last_bar_return = bar_return.where(is_last_bar)

    # Desviación típica de los retornos de las últimas N últimas-barras-de-sesión
    # (usando solo valores pasados, sin mirar hacia adelante)
    last_bar_return_filled = last_bar_return.ffill()
    rolling_std = last_bar_return.dropna().rolling(n_sesiones, min_periods=n_sesiones).std()
    rolling_std_full = rolling_std.reindex(df.index).ffill()

    # Volumen de tics de la barra, y su mediana de N sesiones (sobre últimas barras)
    last_bar_volume = volume.where(is_last_bar)
    rolling_median_vol = (
        last_bar_volume.dropna().rolling(n_sesiones, min_periods=n_sesiones).median()
    )
    rolling_median_vol_full = rolling_median_vol.reindex(df.index).ffill()

    # Cierre de la sesión anterior (para referencia de salida), conocido
    # solo a partir de la barra siguiente a la última barra de esa sesión.
    prev_session_close = close.where(is_last_bar).ffill().shift(1)
    prev_session_close = prev_session_close.where(~is_last_bar, np.nan).ffill()

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["is_last_bar"] = is_last_bar
    out["is_first_bar"] = is_first_bar
    out["rolling_std_last_bar_ret"] = rolling_std_full
    out["rolling_median_last_bar_vol"] = rolling_median_vol_full
    out["last_bar_volume"] = last_bar_volume
    out["prev_session_close"] = prev_session_close
    out["threshold"] = -k_sigma * rolling_std_full
    return out


def generate_signals(df, n_sesiones, k_sigma, hold_bars, bars_per_session):
    ind = indicators(df, n_sesiones, k_sigma, hold_bars, bars_per_session)

    close = df["close"]
    n = len(df.index)
    pos = np.arange(n)

    is_last_bar = ind["is_last_bar"].to_numpy()
    is_first_bar = ind["is_first_bar"].to_numpy()
    bar_return = ind["bar_return"].to_numpy()
    threshold = ind["threshold"].to_numpy()
    last_bar_volume = ind["last_bar_volume"].to_numpy()
    median_vol = ind["rolling_median_last_bar_vol"].to_numpy()
    prev_session_close_arr = ind["prev_session_close"].to_numpy()

    # Condición de debilidad en la última barra de la sesión ya cerrada
    weak_last_bar = (
        is_last_bar
        & (bar_return < threshold)
        & (last_bar_volume > median_vol)
        & ~np.isnan(threshold)
        & ~np.isnan(median_vol)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()

    i = 0
    while i < n - 1:
        if weak_last_bar[i] and is_first_bar[i + 1]:
            entry_idx = i + 1
            entries[entry_idx] = True

            prev_close = close_arr[i]  # cierre de la última barra de la sesión anterior

            exit_idx = None
            # Buscar salida: por tiempo (hold_bars desde la apertura) o por
            # precio superando el cierre de la sesión anterior.
            for j in range(entry_idx, min(entry_idx + hold_bars, n - 1) + 1):
                if j > entry_idx and close_arr[j] > prev_close:
                    exit_idx = j
                    break
                if j == entry_idx + hold_bars - 1 or j == n - 1:
                    exit_idx = j
                    break
                if j == entry_idx + hold_bars:
                    exit_idx = j
                    break

            if exit_idx is None:
                exit_idx = min(entry_idx + hold_bars, n - 1)

            if exit_idx <= entry_idx:
                exit_idx = min(entry_idx + 1, n - 1)

            exits[exit_idx] = True
            i = exit_idx
        else:
            i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits