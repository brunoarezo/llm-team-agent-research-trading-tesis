import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "close_pos_max": (0.15, 0.55, "float"),
    "hold_bars": (2, 10, "int"),
    "bars_per_session": (4, 10, "int"),
    "stop_enabled": (0, 1, "int"),
}


def _session_id(index, bars_per_session):
    # Agrupa barras consecutivas en sesiones de tamaño fijo bars_per_session.
    n = len(index)
    return np.arange(n) // bars_per_session


def _session_stats(df, session_id):
    # Para cada sesión calcula high, low, close (de la última barra cerrada
    # de esa sesión) y retorno de sesión (close vs open de la primera barra).
    tmp = pd.DataFrame(index=df.index)
    tmp["sid"] = session_id
    tmp["open"] = df["open"]
    tmp["high"] = df["high"]
    tmp["low"] = df["low"]
    tmp["close"] = df["close"]

    grp = tmp.groupby("sid")
    sess_high = grp["high"].transform("max")
    sess_low = grp["low"].transform("min")
    sess_open_first = grp["open"].transform("first")
    sess_close_last = grp["close"].transform("last")

    return sess_high, sess_low, sess_open_first, sess_close_last


def indicators(df, close_pos_max, hold_bars, bars_per_session, stop_enabled):
    eps = 1e-9
    n = len(df)
    session_id = _session_id(df.index, bars_per_session)

    sess_high, sess_low, sess_open_first, sess_close_last = _session_stats(df, session_id)

    # Rango y posición del cierre dentro del rango de cada sesión,
    # usando solo datos ya observados dentro de esa sesión (max/min hasta la barra actual).
    tmp = pd.DataFrame(index=df.index)
    tmp["sid"] = session_id
    tmp["high"] = df["high"]
    tmp["low"] = df["low"]
    tmp["close"] = df["close"]
    grp = tmp.groupby("sid")
    running_high = grp["high"].cummax()
    running_low = grp["low"].cummin()

    # Valores "finales" de la sesión completa: para no usar datos futuros,
    # se calculan con cummax/cummin que al cierre de la última barra de la
    # sesión coinciden con el máximo/mínimo total de esa sesión. Estos
    # valores solo se usan desplazados una sesión completa hacia atrás.
    final_high_per_bar = running_high
    final_low_per_bar = running_low
    final_close_per_bar = df["close"]

    # Último valor observado de cada sesión (equivalente a los stats de la sesión
    # una vez cerrada), obtenido tomando el último valor dentro del grupo hasta la fecha,
    # pero solo se usará para la sesión d-1, es decir desplazado bars_per_session barras.
    prev_sess_high = final_high_per_bar.shift(bars_per_session)
    prev_sess_low = final_low_per_bar.shift(bars_per_session)
    prev_sess_close = final_close_per_bar.shift(bars_per_session)
    prev_sess_open = sess_open_first.shift(bars_per_session)

    rng = prev_sess_high - prev_sess_low
    close_pos = (prev_sess_close - prev_sess_low) / (rng + eps)
    prev_session_return = prev_sess_close - prev_sess_open

    # Posición de la barra dentro de la sesión actual (0 = primera barra).
    bar_in_session = np.arange(n) % bars_per_session

    # Low de la primera barra de la sesión actual (para el stop).
    tmp2 = pd.DataFrame(index=df.index)
    tmp2["sid"] = session_id
    tmp2["low"] = df["low"]
    first_bar_low = tmp2.groupby("sid")["low"].transform("first")

    out = pd.DataFrame(index=df.index)
    out["close_pos_prev_session"] = close_pos
    out["prev_session_return"] = prev_session_return
    out["bar_in_session"] = bar_in_session
    out["first_bar_low_session"] = first_bar_low
    out["rng_prev_session"] = rng
    return out


def generate_signals(df, close_pos_max, hold_bars, bars_per_session, stop_enabled):
    ind = indicators(df, close_pos_max, hold_bars, bars_per_session, stop_enabled)
    n = len(df)

    bar_in_session = ind["bar_in_session"].values
    close_pos = ind["close_pos_prev_session"].values
    prev_ret = ind["prev_session_return"].values
    first_bar_low = ind["first_bar_low_session"].values
    close = df["close"].values

    is_first_bar = bar_in_session == 1  # primera barra ya CERRADA de la sesión actual
    # (bar_in_session == 0 es la barra que abre la sesión y aún no está cerrada
    # en el momento de decidir la entrada; usamos la segunda posición, índice 1,
    # como "cierre de la primera barra de la sesión americana", ya con la vela
    # de apertura completamente formada).

    cond_range = close_pos <= close_pos_max
    cond_down = prev_ret < 0
    valid = ~np.isnan(close_pos) & ~np.isnan(prev_ret)

    entry_signal = is_first_bar & cond_range & cond_down & valid

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    session_id = _session_id(df.index, bars_per_session)

    i = 0
    while i < n:
        if entry_signal[i]:
            entries[i] = True
            sid = session_id[i]
            stop_level = first_bar_low[i]
            target_exit_idx = i + hold_bars
            j = i + 1
            exited = False
            while j < n and session_id[j] == sid:
                if j >= target_exit_idx:
                    exits[j] = True
                    exited = True
                    break
                if stop_enabled == 1 and not np.isnan(stop_level) and close[j] < stop_level:
                    exits[j] = True
                    exited = True
                    break
                j += 1
            if not exited:
                # salir en la última barra de la sesión si no se alcanzó antes
                k = j
                if k >= n:
                    k = n - 1
                else:
                    # retroceder hasta la última barra de la misma sesión
                    while k + 1 < n and session_id[k + 1] == sid:
                        k += 1
                exits[k] = True
        i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits