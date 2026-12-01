import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.5, 3.0, "float"),
    "tercio_umbral": (0.2, 0.45, "float"),
    "min_barras_sesion": (3, 10, "int"),
}


def _session_date(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, umbral_caida, tercio_umbral, min_barras_sesion):
    session = _session_date(df)

    # Posición de cada barra dentro de su sesión (0-indexed)
    bar_idx = session.groupby(session).cumcount()

    # Primer close de cada sesión, propagado hacia adelante (solo pasado)
    first_close = df["close"].groupby(session).transform("first")

    # Retorno acumulado de la sesión en curso hasta la barra actual (usa solo datos ya vistos)
    session_return = (df["close"] - first_close) / first_close * 100.0

    # Rango de la barra actual y posición del cierre dentro de ese rango
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_in_range = (df["close"] - df["low"]) / bar_range

    # Conteo de barras vistas en la sesión actual (para saber si hay suficientes)
    bars_seen = bar_idx + 1

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["close_pos_in_range"] = close_pos_in_range
    out["bars_seen_in_session"] = bars_seen
    return out


def generate_signals(df, umbral_caida, tercio_umbral, min_barras_sesion):
    session = _session_date(df)
    ind = indicators(df, umbral_caida, tercio_umbral, min_barras_sesion)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    session_vals = session.values
    is_last_bar_of_session = np.empty(n, dtype=bool)
    is_last_bar_of_session[:-1] = session_vals[:-1] != session_vals[1:]
    is_last_bar_of_session[-1] = True  # última barra del dataset es cierre de su sesión

    # Condiciones de entrada: solo en la última barra de cada sesión,
    # con suficientes barras ya vistas, caída acumulada y cierre en tercio inferior del rango.
    cond_last_bar = is_last_bar_of_session
    cond_enough_bars = ind["bars_seen_in_session"].values >= min_barras_sesion
    cond_drop = ind["session_return"].values < -umbral_caida
    cond_lower_third = ind["close_pos_in_range"].values <= tercio_umbral

    entry_mask = cond_last_bar & cond_enough_bars & cond_drop & cond_lower_third
    entry_mask = np.nan_to_num(entry_mask.astype(float), nan=0.0).astype(bool)
    entries[:] = entry_mask

    # Salida: en la primera barra de la siguiente sesión disponible tras una entrada.
    is_first_bar_of_session = np.empty(n, dtype=bool)
    is_first_bar_of_session[0] = True
    is_first_bar_of_session[1:] = session_vals[1:] != session_vals[:-1]

    entry_positions = np.flatnonzero(entry_mask)
    first_bar_positions = np.flatnonzero(is_first_bar_of_session)

    exit_mask = np.zeros(n, dtype=bool)
    for pos in entry_positions:
        # Buscar la siguiente barra que sea inicio de sesión, estrictamente posterior a la entrada.
        candidates = first_bar_positions[first_bar_positions > pos]
        if len(candidates) > 0:
            exit_mask[candidates[0]] = True
        else:
            # No hay sesión siguiente disponible: cerrar en la última barra del dataset.
            exit_mask[n - 1] = True

    exits[:] = exit_mask

    return entries, exits