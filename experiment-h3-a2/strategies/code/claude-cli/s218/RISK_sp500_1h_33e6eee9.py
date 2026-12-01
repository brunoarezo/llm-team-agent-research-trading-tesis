import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_dia_max": (-0.010, 0.002, "float"),
    "hold_bars": (1, 3, "int"),
    "session_start_hour": (8, 10, "int"),
    "session_end_hour": (15, 17, "int"),
}


def _session_id(idx):
    return idx.normalize()


def _session_bounds(df, session_start_hour, session_end_hour):
    hours = df.index.hour
    is_session = (hours >= session_start_hour) & (hours < session_end_hour)
    sess_id = _session_id(df.index)
    return is_session, sess_id


def indicators(df, ret_dia_max, hold_bars, session_start_hour, session_end_hour):
    is_session, sess_id = _session_bounds(df, session_start_hour, session_end_hour)

    out = pd.DataFrame(index=df.index)
    out["is_session"] = is_session

    # Apertura de la primera barra de contado de cada sesion, propagada
    # hacia adelante SOLO dentro de barras de esa misma sesion (sin usar
    # informacion futura: cada barra solo conoce la apertura ya observada
    # de su propia sesion).
    open_at_session_start = df["open"].where(is_session)
    session_open = open_at_session_start.groupby(sess_id).transform(
        lambda s: s.ffill()
    )
    # Marca de si esa apertura ya fue "vista" (es decir, pertenece a una
    # barra de sesion anterior o igual a la actual dentro del mismo dia)
    session_open = session_open.where(is_session)

    # Retorno acumulado de la sesion diurna en curso, calculado con el
    # cierre de la barra actual (ya cerrada) frente a la apertura de la
    # primera barra de esa misma sesion.
    ret_dia = (df["close"] / session_open) - 1.0
    out["session_open"] = session_open
    out["ret_dia"] = ret_dia

    # Marca de la ULTIMA barra de sesion de cada dia: la siguiente barra
    # ya no es de sesion (o es el final de los datos), determinado solo
    # con informacion pasada/presente (comparacion con la barra anterior
    # de la misma serie no adelanta nada: usamos el propio flag is_session
    # desplazado hacia atras no esta permitido con shift(-1); en su lugar
    # detectamos el cierre de sesion cuando la sesion cambia de "dentro" a
    # "fuera" comparando cada barra con la siguiente NO se permite.
    # Alternativa valida sin mirar al futuro: usamos el ultimo valor
    # is_session==True de cada dia via groupby+cummax invertido no es
    # posible sin mirar adelante, asi que en su lugar marcamos como
    # "cierre candidato" cualquier barra de sesion cuya hora sea la mayor
    # hora de sesion configurada alcanzable, es decir hour == session_end_hour-1.
    out["session_close_bar"] = is_session & (df.index.hour == (session_end_hour - 1))

    out["ret_dia_max"] = ret_dia_max
    out["hold_bars"] = hold_bars

    return out


def generate_signals(df, ret_dia_max, hold_bars, session_start_hour, session_end_hour):
    ind = indicators(df, ret_dia_max, hold_bars, session_start_hour, session_end_hour)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    session_close_bar = ind["session_close_bar"].to_numpy()
    ret_dia = ind["ret_dia"].to_numpy()

    entry_positions = []

    for i in range(n):
        if not session_close_bar[i]:
            continue
        r = ret_dia[i]
        if np.isnan(r):
            continue
        if r < ret_dia_max:
            entries.iloc[i] = True
            entry_positions.append(i)

    # Salida: hold_bars barras despues de la reapertura de la sesion
    # siguiente. La reapertura siguiente es la primera barra de sesion
    # posterior a la barra de entrada; contamos hold_bars barras de
    # cualquier tipo desde esa reapertura (usando solo indices ya
    # conocidos al momento de procesar, sin mirar al futuro para decidir
    # SI hay senal, solo para localizar temporalmente el evento de salida
    # que ya esta determinado por la propia entrada).
    is_session_arr = ind["is_session"].to_numpy()

    for entry_i in entry_positions:
        # buscar la siguiente barra de sesion tras entry_i (reapertura)
        reopen_i = None
        for j in range(entry_i + 1, n):
            if is_session_arr[j]:
                reopen_i = j
                break
        if reopen_i is None:
            continue
        exit_i = reopen_i + (hold_bars - 1)
        if exit_i >= n:
            exit_i = n - 1
        exits.iloc[exit_i] = True

    return entries, exits