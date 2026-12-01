import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_disp": (0.5, 2.5, "float"),
    "session_frac": (0.5, 0.9, "float"),
    "hold_bars": (1, 10, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _us_session_id_and_frac(index):
    """
    Construye para cada barra: el id de sesion americana a la que pertenece
    y la fraccion de progreso dentro de esa sesion (0 = apertura, 1 = ultima
    barra observada de esa sesion hasta el momento).

    Se asume que las barras vienen en horario continuo (30min) y que la
    sesion americana del contado de EE. UU. abre a las 14:30 UTC y cierra a
    las 21:00 UTC (aprox. 9:30-16:00 hora de Nueva York). Todo se calcula
    solo con datos ya conocidos hasta la barra actual (sin mirar el futuro).
    """
    idx = pd.DatetimeIndex(index)
    # Hora del dia en fraccion (0-24), usando el índice tal cual (naive o UTC)
    minutes_of_day = idx.hour * 60 + idx.minute
    session_open_min = 14 * 60 + 30   # 14:30
    session_close_min = 21 * 60       # 21:00

    in_session = (minutes_of_day >= session_open_min) & (minutes_of_day < session_close_min)

    # id de sesion: cambia cada vez que la fecha calendario cambia
    day_id = idx.normalize()
    session_id = pd.Series(np.where(in_session, day_id.astype(np.int64), -1),
                            index=idx)

    total_session_minutes = session_close_min - session_open_min
    progreso = (minutes_of_day - session_open_min) / total_session_minutes
    progreso = np.clip(progreso, 0.0, 1.0)
    progreso = pd.Series(np.where(in_session, progreso, np.nan), index=idx)

    return session_id, in_session, progreso


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, atr_n, k_disp, session_frac, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr = _atr(df, atr_n)

    session_id, in_session, progreso = _us_session_id_and_frac(df.index)

    # Precio de apertura de la sesion americana: primer close disponible
    # de cada sesion (usando el open de esa barra, conocido en el cierre
    # de la barra anterior a efectos de no usar futuro: aqui tomamos el
    # 'open' de la primera barra de la sesion, que es informacion ya
    # publicada al abrir esa barra).
    open_col = df["open"]
    session_id_valid = session_id.where(in_session)
    # open de sesion: primer 'open' de cada grupo de sesion valido, propagado hacia adelante
    session_open = open_col.where(in_session).groupby(session_id_valid).transform("first")
    session_open = session_open.where(in_session)

    # Desplazamiento acumulado de sesion normalizado por ATR
    despl = (close - session_open) / atr
    despl = despl.where(in_session)

    # Rango de la barra y posicion del cierre dentro de ese rango (absorcion)
    bar_range = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / bar_range

    out = pd.DataFrame({
        "atr": atr,
        "session_open": session_open,
        "session_progress": progreso,
        "session_displacement": despl,
        "close_pos_in_range": pos_en_rango,
        "in_us_session": in_session.astype(float),
    }, index=df.index)

    return out


def generate_signals(df, atr_n, k_disp, session_frac, hold_bars, stop_atr):
    ind = indicators(df, atr_n, k_disp, session_frac, hold_bars, stop_atr)

    close = df["close"]
    n = len(df)

    session_id, in_session, _ = _us_session_id_and_frac(df.index)

    ultimo_tercio = ind["session_progress"] >= session_frac
    despl_extremo = ind["session_displacement"] < -k_disp
    absorcion = ind["close_pos_in_range"] > 0.5

    cond_barra_cerrada = (
        in_session.to_numpy()
        & ultimo_tercio.fillna(False).to_numpy()
        & despl_extremo.fillna(False).to_numpy()
        & absorcion.fillna(False).to_numpy()
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    sess_id_arr = session_id.to_numpy()
    in_sess_arr = in_session.to_numpy()

    ya_entro_en_sesion = {}
    pos_abierta = False
    entry_idx = -1
    entry_sess_id = None

    for i in range(n):
        if pos_abierta:
            barras_transcurridas = i - entry_idx
            # fin de la sesion americana: barra actual ya no pertenece
            # a la sesion de entrada, o esta es la ultima barra en sesion
            fin_por_tiempo = barras_transcurridas >= hold_bars
            # fin de sesion: la barra actual ya no esta en la misma sesion
            # americana que la entrada (o dejo de estar en sesion)
            fin_de_sesion = (not in_sess_arr[i]) or (sess_id_arr[i] != entry_sess_id)

            if fin_por_tiempo or fin_de_sesion:
                exits[i] = True
                pos_abierta = False
                entry_idx = -1
                entry_sess_id = None
                continue

        if not pos_abierta and i >= 1 and cond_barra_cerrada[i - 1]:
            sid = sess_id_arr[i - 1]
            if sid != -1 and not ya_entro_en_sesion.get(sid, False):
                entries[i] = True
                pos_abierta = True
                entry_idx = i
                entry_sess_id = sid
                ya_entro_en_sesion[sid] = True

    # Aplicar stop de perdidas: si durante la posicion abierta el precio
    # cae stop_atr * ATR desde el precio de entrada, se sale en esa barra.
    entry_price = np.nan
    entry_atr = np.nan
    pos_abierta = False
    for i in range(n):
        if entries[i]:
            pos_abierta = True
            entry_price = close.iloc[i]
            entry_atr = ind["atr"].iloc[i]
        if pos_abierta and not entries[i]:
            if not np.isnan(entry_atr):
                stop_price = entry_price - stop_atr * entry_atr
                if df["low"].iloc[i] <= stop_price:
                    exits[i] = True
            if exits[i]:
                pos_abierta = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits