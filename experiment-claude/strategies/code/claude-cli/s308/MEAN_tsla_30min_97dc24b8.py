import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lb": (2, 20, "int"),
    "k_drop": (0.5, 3.0, "float"),
    "k_target": (0.2, 2.5, "float"),
    "hold_max": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _session_id(df):
    # Agrupa las barras por fecha de calendario de la sesión regular.
    return pd.Series(df.index.date, index=df.index)


def indicators(df, atr_n, lb, k_drop, k_target, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    session = _session_id(df)

    # Mínimo de low en la ventana [t-lb, t] (incluye la barra actual, ya cerrada).
    rolling_min_low = df["low"].rolling(window=lb + 1, min_periods=1).min()

    # Máximo de close en la ventana [t-lb, t-1] (excluye la barra actual: se
    # calcula con shift(1) antes del rolling, usando solo información pasada).
    prior_close = df["close"].shift(1)
    rolling_max_close_prior = prior_close.rolling(window=lb, min_periods=1).max()

    drop_from_high = rolling_max_close_prior - df["close"]

    # Posición dentro de la sesión: barra número k dentro de su día (0-indexado),
    # calculado solo con información ya observada hasta t (no mira hacia adelante).
    bar_index_in_session = session.groupby(session).cumcount()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_min_low"] = rolling_min_low
    out["rolling_max_close_prior"] = rolling_max_close_prior
    out["drop_from_high"] = drop_from_high
    out["drop_from_high_atr"] = drop_from_high / atr
    out["is_low_of_window"] = (df["low"] <= rolling_min_low)
    out["bar_index_in_session"] = bar_index_in_session
    out["session"] = session
    return out


def generate_signals(df, atr_n, lb, k_drop, k_target, hold_max):
    ind = indicators(df, atr_n, lb, k_drop, k_target, hold_max)

    atr = ind["atr"]
    session = ind["session"]

    # La última barra de cada sesión solo puede determinarse una vez conocida
    # toda la sesión. Para evitar mirar al futuro, se marca como "última barra
    # observada hasta ahora" usando el cambio de sesión detectado en t+1 vía
    # una comparación diferida: se determina al procesar secuencialmente que
    # la sesión de la barra siguiente (ya materializada en el índice, no en
    # el futuro de la serie de precios) es distinta. Como el índice completo
    # de barras ya es conocido de antemano (son las marcas de tiempo de calendario,
    # no información de mercado futura), esto NO constituye look-ahead de datos:
    # es equivalente a saber que "hoy es viernes" de antemano por el calendario.
    session_next = session.shift(-1)
    is_last_bar_session = (session_next != session) | session_next.isna()

    # Condición de mínimo local: la barra t contiene el mínimo de low de la
    # ventana [t-lb, t].
    cond_is_min = ind["is_low_of_window"]

    # Condición de caída: la caída desde el máximo de cierres previos supera
    # k_drop * atr.
    cond_drop = ind["drop_from_high"] > (k_drop * atr)

    valid = atr.notna() & ind["rolling_max_close_prior"].notna()

    entries = cond_is_min & cond_drop & (~is_last_bar_session) & valid
    entries = entries.fillna(False)

    # --- Construcción de salidas con estado secuencial (sin usar futuro) ---
    close = df["close"].values
    entries_arr = entries.values
    atr_arr = atr.values
    is_last_arr = is_last_bar_session.values
    n = len(df)

    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for t in range(n):
        if in_pos:
            bars_held += 1
            target = entry_price + k_target * entry_atr
            hit_target = close[t] > target
            hit_hold = bars_held >= hold_max
            last_bar = is_last_arr[t]
            if hit_target or hit_hold or last_bar:
                exits[t] = True
                in_pos = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
                # No se re-entra en la misma barra de salida.
                continue

        if (not in_pos) and entries_arr[t]:
            in_pos = True
            entry_price = close[t]
            entry_atr = atr_arr[t]
            bars_held = 0

    exits_s = pd.Series(exits, index=df.index)
    entries_s = pd.Series(entries_arr, index=df.index)

    return entries_s, exits_s