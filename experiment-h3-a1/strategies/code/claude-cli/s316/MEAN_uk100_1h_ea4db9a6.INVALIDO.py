import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_umbral": (0.001, 0.015, "float"),
    "atr_n": (5, 30, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "bars_per_session": (5, 12, "int"),
}


def _session_id(df):
    # Agrupa barras en sesiones diarias según cambio de fecha (asumiendo 1h y sesión continua diaria).
    return pd.Series(df.index.date, index=df.index)


def _session_stats(df, bars_per_session):
    session = _session_id(df)
    n = len(df)
    sess_change = session.ne(session.shift(1))
    sess_change.iloc[0] = True

    # Posición de la barra dentro de la sesión (0 = apertura)
    pos_in_session = np.zeros(n, dtype=int)
    cnt = -1
    prev_sess = None
    session_vals = session.values
    for i in range(n):
        if session_vals[i] != prev_sess:
            cnt = 0
            prev_sess = session_vals[i]
        else:
            cnt += 1
        pos_in_session[i] = cnt
    pos_in_session = pd.Series(pos_in_session, index=df.index)

    # Close de la última barra de la sesión anterior: se toma el close previo a cada cambio de sesión
    prev_session_close = pd.Series(np.nan, index=df.index)
    open_first_bar = pd.Series(np.nan, index=df.index)
    low_first_bar = pd.Series(np.nan, index=df.index)

    last_close_prev = np.nan
    cur_open_first = np.nan
    cur_low_first = np.nan
    for i in range(n):
        if sess_change.iloc[i]:
            if i > 0:
                last_close_prev = df["close"].iloc[i - 1]
            cur_open_first = df["open"].iloc[i]
            cur_low_first = df["low"].iloc[i]
        prev_session_close.iloc[i] = last_close_prev
        open_first_bar.iloc[i] = cur_open_first
        low_first_bar.iloc[i] = cur_low_first

    return pos_in_session, prev_session_close, open_first_bar, low_first_bar


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, gap_umbral, atr_n, vol_mult, bars_per_session):
    pos_in_session, prev_session_close, open_first_bar, low_first_bar = _session_stats(df, bars_per_session)

    gap = (open_first_bar / prev_session_close) - 1.0

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_ref = atr.shift(atr_n)
    vol_ratio = atr / atr_ref

    out = pd.DataFrame(index=df.index)
    out["pos_in_session"] = pos_in_session
    out["prev_session_close"] = prev_session_close
    out["open_first_bar"] = open_first_bar
    out["low_first_bar"] = low_first_bar
    out["gap"] = gap
    out["atr"] = atr
    out["atr_ref"] = atr_ref
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, gap_umbral, atr_n, vol_mult, bars_per_session):
    ind = indicators(df, gap_umbral, atr_n, vol_mult, bars_per_session)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_bar2 = ind["pos_in_session"] == 1  # segunda barra de la sesión (índice 0 = apertura)
    gap_condition = ind["gap"] < -gap_umbral
    stabilization = df["close"] > df["open"]
    vol_ok = ind["vol_ratio"] < vol_mult

    entry_cond = is_bar2 & gap_condition & stabilization & vol_ok
    entries = entry_cond.fillna(False)

    # Gestión de salidas: recorrido barra a barra dentro de cada posición abierta
    in_position = False
    entry_prev_close_level = np.nan
    entry_low_first_bar = np.nan
    entry_session_val = None

    session = _session_id(df)
    session_vals = session.values

    entries_arr = entries.values
    close_arr = df["close"].values
    pos_arr = ind["pos_in_session"].values
    prev_close_arr = ind["prev_session_close"].values
    low_first_arr = ind["low_first_bar"].values

    # Determinar si una barra es la última de su sesión (siguiente barra pertenece a otra sesión o es la última fila)
    is_last_of_session = np.zeros(n, dtype=bool)
    for i in range(n):
        if i == n - 1 or session_vals[i + 1] != session_vals[i]:
            is_last_of_session[i] = True

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            hit_fill = close_arr[i] >= entry_prev_close_level
            hit_invalid = close_arr[i] < entry_low_first_bar
            hit_session_end = is_last_of_session[i]
            if hit_fill or hit_invalid or hit_session_end:
                exits_arr[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            entry_prev_close_level = prev_close_arr[i]
            entry_low_first_bar = low_first_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits