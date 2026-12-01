import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buffer_bps": (5.0, 25.0, "float"),
    "hold_bars": (2, 6, "int"),
    "buffer_stop_bps": (20.0, 50.0, "float"),
    "min_close_pos": (0.4, 0.8, "float"),
}


def _session_id(index):
    # Agrupa barras por día de sesión (fecha del timestamp local del índice)
    return index.normalize()


def indicators(df, buffer_bps, hold_bars, buffer_stop_bps, min_close_pos):
    eps = 1e-9
    sess = _session_id(df.index)

    # Número de barra dentro de la sesión (0 = primera barra, ya formada)
    bar_num = pd.Series(range(len(df)), index=df.index).groupby(sess).cumcount()

    # min_1h: mínimo de la primera barra de la sesión (bar_num == 0),
    # propagado hacia adelante dentro de la misma sesión. Nunca usa la barra en curso.
    first_bar_low = df["low"].where(bar_num == 0)
    min_1h = first_bar_low.groupby(sess).transform(lambda s: s.ffill())

    # Tamaño del rango propio de cada barra y posición del cierre dentro de él
    bar_range = (df["high"] - df["low"]).clip(lower=eps)
    close_pos = (df["close"] - df["low"]) / bar_range

    # Perforación efectiva por debajo de min_1h (en puntos básicos del precio)
    penetration_bps = (min_1h - df["low"]) / min_1h.replace(0, np.nan) * 10000.0

    # Número total de barras en la sesión (conocido solo al final, pero usamos
    # el conteo acumulado de barras restantes vía conteo total por sesión,
    # calculado con datos ya observados hasta el momento no es posible sin
    # mirar el futuro; en su lugar usamos el rank inverso dentro del día
    # basado en el tamaño de sesión conocido empíricamente por el propio
    # historial de bar_num, recalculado con el máximo bar_num visto hasta la
    # barra actual dentro de la sesión - esto es causal porque solo usa datos
    # pasados y presentes).
    bars_seen_so_far = bar_num + 1

    out = pd.DataFrame(index=df.index)
    out["min_1h"] = min_1h
    out["bar_num"] = bar_num
    out["close_pos"] = close_pos
    out["penetration_bps"] = penetration_bps
    out["recovered"] = (df["close"] > min_1h).astype(float)
    out["bars_seen_so_far"] = bars_seen_so_far.astype(float)
    return out


def generate_signals(df, buffer_bps, hold_bars, buffer_stop_bps, min_close_pos):
    eps = 1e-9
    ind = indicators(df, buffer_bps, hold_bars, buffer_stop_bps, min_close_pos)
    sess = _session_id(df.index)

    min_1h = ind["min_1h"]
    bar_num = ind["bar_num"]
    close_pos = ind["close_pos"]
    penetration_bps = ind["penetration_bps"]

    low = df["low"]
    close = df["close"]

    # Último índice de barra de cada sesión (barra de cierre de sesión)
    session_last_idx = pd.Series(df.index, index=df.index).groupby(sess).transform("last")
    is_last_bar = df.index.to_series(index=df.index) == session_last_idx

    # Penúltima barra de sesión (para exigir al menos 2 barras de margen al cierre)
    # bars_remaining = posición desde el final dentro de la sesión (0 = última barra)
    bar_num_from_end = pd.Series(range(len(df)), index=df.index).groupby(sess).cumcount(ascending=False)

    has_min_1h = min_1h.notna() & (bar_num > 0)

    cond_penetration = penetration_bps > buffer_bps
    cond_recovery = close > min_1h
    cond_close_pos = close_pos > min_close_pos
    cond_margin = bar_num_from_end >= 2  # evita las 2 últimas barras de la sesión

    raw_signal = (
        has_min_1h
        & cond_penetration
        & cond_recovery
        & cond_close_pos
        & cond_margin
    ).fillna(False)

    # Una sola entrada por sesión: la primera señal válida del día
    is_first_signal = raw_signal & (
        raw_signal.groupby(sess).cumsum() == 1
    )

    entries = is_first_signal.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    sess_arr = sess.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    min_1h_arr = min_1h.to_numpy()

    for pos in entry_positions:
        entry_low = low_arr[pos]
        stop_level = entry_low * (1.0 - buffer_stop_bps / 10000.0)
        entry_session = sess_arr[pos]
        exit_pos = None

        j = pos + 1
        bars_held = 0
        while j < n and sess_arr[j] == entry_session:
            bars_held += 1
            # (c) invalidación por caída por debajo del stop, evaluado al cierre
            if close_arr[j] < stop_level:
                exit_pos = j
                break
            # (a) han pasado hold_bars barras
            if bars_held >= hold_bars:
                exit_pos = j
                break
            j += 1

        if exit_pos is None:
            # (b) última barra de la sesión (o fin de datos): salir en la última
            # barra disponible de esa sesión, nunca overnight
            k = pos + 1
            last_in_session = pos
            while k < n and sess_arr[k] == entry_session:
                last_in_session = k
                k += 1
            if last_in_session > pos:
                exit_pos = last_in_session
            else:
                # no hay más barras en la sesión tras la entrada (caso límite,
                # no debería ocurrir por el filtro de margen); salir en la propia
                exit_pos = pos

        exits.iloc[exit_pos] = True

    return entries, exits