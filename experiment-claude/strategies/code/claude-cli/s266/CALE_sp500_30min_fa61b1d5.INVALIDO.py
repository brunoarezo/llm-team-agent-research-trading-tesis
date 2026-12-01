import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (11, 15, "int"),
    "hora_salida": (14, 16, "int"),
    "umbral_ret": (-0.03, 0.0, "float"),
    "hold_max": (1, 6, "int"),
}


def _session_start_flags(idx):
    # Primera barra de cada sesion (cambio de dia)
    dates = idx.normalize()
    return dates != np.concatenate([[pd.NaT], dates[:-1]])


def indicators(df, hora_entrada, hora_salida, umbral_ret, hold_max):
    idx = df.index
    dates = idx.normalize()
    is_session_start = pd.Series(dates != dates.to_series().shift(1), index=idx)
    is_session_start.iloc[0] = True

    session_id = is_session_start.cumsum()

    open_price = df["open"]
    close_price = df["close"]

    # Precio de apertura de la sesion (primera barra), propagado hacia adelante SOLO dentro de la sesion
    session_open = open_price.where(is_session_start).groupby(session_id).transform("first")

    # Retorno acumulado de la sesion hasta la barra actual (usando el cierre ya conocido de esa barra)
    session_ret = close_price / session_open - 1.0

    hora = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)  # lunes=0 ... domingo=6

    out = pd.DataFrame(index=idx)
    out["session_id"] = session_id
    out["session_open"] = session_open
    out["session_ret"] = session_ret
    out["hora"] = hora
    out["dow"] = dow
    out["hora_entrada"] = hora_entrada
    out["hora_salida"] = hora_salida
    out["umbral_ret"] = umbral_ret
    out["hold_max"] = hold_max
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_ret, hold_max):
    ind = indicators(df, hora_entrada, hora_salida, umbral_ret, hold_max)

    dow_ok = ind["dow"].isin([1, 2, 3])  # martes, miercoles, jueves
    hora_ok = ind["hora"] == hora_entrada
    ret_ok = ind["session_ret"] < umbral_ret

    entries = (dow_ok & hora_ok & ret_ok).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    hora_arr = ind["hora"].to_numpy()
    session_arr = ind["session_id"].to_numpy()

    for pos in entry_positions:
        entry_pos_bar = pos + 1  # la entrada se ejecuta en la apertura de la barra siguiente
        if entry_pos_bar >= n:
            continue
        session_of_entry = session_arr[pos]
        limit_by_hold = min(entry_pos_bar + hold_max, n - 1)
        exit_pos = limit_by_hold
        for j in range(entry_pos_bar, limit_by_hold + 1):
            if session_arr[j] != session_of_entry:
                # se salio de la sesion sin encontrar hora_salida: cerrar en la ultima barra valida de esa sesion
                exit_pos = j - 1 if j - 1 >= entry_pos_bar else entry_pos_bar
                break
            if hora_arr[j] == hora_salida:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits