import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (15, 150, "int"),
    "z_gap": (0.75, 2.5, "float"),
    "frac_rango": (0.2, 0.8, "float"),
    "hold_max": (2, 8, "int"),
}


def _session_masks(df):
    """Devuelve (is_first_bar, is_last_bar) sin usar shift sobre el índice
    (eso es lo que dispara NullFrequencyError en índices intradía sin freq
    fija). Todo el trabajo se hace sobre Series normales, nunca sobre el
    DatetimeIndex en sí."""
    session_dates = pd.Series(df.index.normalize(), index=df.index)
    prev_dates = session_dates.shift(1)  # shift de Series, no del índice: seguro
    is_first_bar = (session_dates != prev_dates)
    is_first_bar.iloc[0] = True

    session_id = is_first_bar.cumsum()
    # La última aparición de cada id de sesión es la última barra de esa sesión.
    is_last_bar = ~session_id.duplicated(keep="last")

    return is_first_bar, is_last_bar, session_id


def indicators(df, vol_window, z_gap, frac_rango, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    is_first_bar, is_last_bar, session_id = _session_masks(df)

    prev_close = close.shift(1)  # cierre de la barra anterior (última de la sesión previa
                                  # cuando la barra actual es la primera de una sesión nueva)
    gap_raw = open_ / prev_close - 1.0
    gap_first = gap_raw.where(is_first_bar)

    # sigma del gap calculada solo sobre barras "primera de sesión", en orden de
    # ocurrencia, y desplazada una sesión para no usar el propio gap actual.
    gap_only = gap_first.dropna()
    sigma_on_sessions = gap_only.rolling(vol_window, min_periods=vol_window).std()
    sigma_on_sessions = sigma_on_sessions.shift(1)  # excluye la sesión actual
    sigma_gap = sigma_on_sessions.reindex(df.index)

    rng = (high - low).replace(0.0, np.nan)
    frac_pos = (close - low) / rng

    gap_threshold = -z_gap * sigma_gap

    out = pd.DataFrame(
        {
            "gap": gap_first,
            "sigma_gap": sigma_gap,
            "gap_threshold": gap_threshold,
            "frac_pos": frac_pos,
            "is_first_bar": is_first_bar.astype(float),
            "is_last_bar": is_last_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_window, z_gap, frac_rango, hold_max):
    ind = indicators(df, vol_window, z_gap, frac_rango, hold_max)
    is_first_bar, is_last_bar, session_id = _session_masks(df)

    cond_gap = ind["gap"] <= ind["gap_threshold"]
    cond_frac = ind["frac_pos"] >= frac_rango

    raw_entry = (is_first_bar & cond_gap.fillna(False) & cond_frac.fillna(False))

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    is_last_bar_arr = is_last_bar.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if is_last_bar_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        elif raw_entry_arr[i]:
            entries[i] = True
            in_position = True
            bars_held = 0
            # sesión de una sola barra: no hay más barras para salir, cerrar ya
            if is_last_bar_arr[i]:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits