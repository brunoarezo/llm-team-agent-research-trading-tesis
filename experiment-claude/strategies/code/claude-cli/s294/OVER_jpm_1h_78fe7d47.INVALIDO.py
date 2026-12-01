import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_cierre": (0.3, 0.7, "float"),
    "session_bars": (5, 9, "int"),
    "confirm_bars": (1, 4, "int"),
}


def _session_id(df, session_bars):
    # Agrupa barras consecutivas en sesiones de tamaño fijo (asumiendo barras
    # de 1h regulares y consecutivas dentro de la sesión regular).
    n = len(df)
    return pd.Series(np.arange(n) // session_bars, index=df.index)


def indicators(df, pos_cierre, session_bars, confirm_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    sess = _session_id(df, session_bars)
    bar_in_session = pd.Series(np.arange(len(df)), index=df.index) - sess.groupby(sess).transform("idxmin").apply(
        lambda x: 0
    )
    # posición de la barra dentro de la sesión (0 = primera barra del día)
    bar_pos = df.groupby(sess).cumcount()

    # máximo/mínimo/apertura acumulados dentro de la sesión, usando solo
    # barras ya cerradas hasta la actual (inclusive), nunca futuras
    day_high_so_far = high.groupby(sess).cummax()
    day_low_so_far = low.groupby(sess).cummin()
    day_open_so_far = open_.groupby(sess).transform("first")

    day_range = day_high_so_far - day_low_so_far
    close_pos_level = day_low_so_far + pos_cierre * day_range

    # última barra de la sesión: la de mayor bar_pos dentro del grupo
    last_bar_of_session = bar_pos == (df.groupby(sess)["close"].transform("size") - 1)

    session_return_so_far = close / day_open_so_far - 1.0

    out = pd.DataFrame(index=df.index)
    out["session_id"] = sess
    out["bar_pos"] = bar_pos
    out["day_high_so_far"] = day_high_so_far
    out["day_low_so_far"] = day_low_so_far
    out["day_open_so_far"] = day_open_so_far
    out["close_pos_level"] = close_pos_level
    out["last_bar_of_session"] = last_bar_of_session
    out["session_return_so_far"] = session_return_so_far
    return out


def generate_signals(df, pos_cierre, session_bars, confirm_bars):
    ind = indicators(df, pos_cierre, session_bars, confirm_bars)
    close = df["close"]

    weak_close = close < ind["close_pos_level"]
    negative_session = ind["session_return_so_far"] < 0

    raw_entry = ind["last_bar_of_session"] & weak_close & negative_session

    entries = raw_entry.fillna(False)

    # Salida: cierre de la barra número `confirm_bars` (contando desde 0)
    # de la sesión siguiente a la de entrada. confirm_bars=1 replica la
    # idea original (primera barra de la sesión siguiente); valores mayores
    # extienden la ventana de salida, cambiando el resultado.
    n = len(df)
    idx_pos = pd.Series(np.arange(n), index=df.index)
    entry_idx = idx_pos[entries]

    exits = pd.Series(False, index=df.index)

    if len(entry_idx) > 0:
        sess = ind["session_id"]
        bar_pos = ind["bar_pos"]
        session_size = df.groupby(sess)["close"].transform("size")

        for i in entry_idx:
            entry_session = sess.iloc[i]
            # buscar la sesión siguiente
            next_session = entry_session + 1
            mask_next = (sess == next_session) & (bar_pos == min(confirm_bars, session_bars - 1))
            candidates = idx_pos[mask_next]
            if len(candidates) > 0:
                exit_i = candidates.iloc[0]
            else:
                # no hay sesión siguiente disponible: salir en la última
                # barra disponible del dataframe
                exit_i = n - 1
            if exit_i > i:
                exits.iloc[exit_i] = True
            elif exit_i == i:
                # caso borde: forzar salida en la barra siguiente si existe
                if i + 1 < n:
                    exits.iloc[i + 1] = True

    return entries, exits