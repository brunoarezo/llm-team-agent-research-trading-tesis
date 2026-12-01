import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_try": (1, 2, "int"),
    "buf_atr": (0.0, 0.5, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_date(index):
    # Sesion = fecha de calendario de cada barra (asume index datetime)
    return pd.Series(index.date, index=index)


def indicators(df, n_try, buf_atr, stop_atr):
    idx = df.index
    hours = pd.Series(idx.hour, index=idx)
    sess = _session_date(idx)

    # ATR(14) sobre barras de 2h
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    # P_low: minimo de low en hour in {16,18,20} de la sesion ANTERIOR (sin look-ahead)
    is_ref_hour = hours.isin([16, 18, 20])
    low_ref = df["low"].where(is_ref_hour)
    # minimo acumulado de low_ref dentro de cada sesion, calculado solo con info ya vista
    df_tmp = pd.DataFrame({"sess": sess, "low_ref": low_ref}, index=idx)
    session_min_so_far = df_tmp.groupby("sess")["low_ref"].cummin()
    # P_low de la sesion actual = el minimo FINAL de la sesion anterior (conocido al cierre
    # de la hour=20 de esa sesion anterior, por tanto disponible para toda la sesion siguiente)
    session_final_min = df_tmp.groupby("sess")["low_ref"].transform("min")
    # el valor final por sesion, desplazado una sesion (shift hacia adelante en el tiempo,
    # no en el tiempo de la barra: se usa el valor ya cerrado de la sesion previa)
    unique_sess = sess.drop_duplicates()
    sess_to_final = session_final_min.groupby(sess).first()
    sess_to_final_prev = sess_to_final.shift(1)
    p_low = sess.map(sess_to_final_prev)
    p_low = pd.Series(p_low.values, index=idx)

    out = pd.DataFrame(index=idx)
    out["atr14"] = atr14
    out["p_low"] = p_low
    out["hour"] = hours
    out["sess"] = sess
    out["low_below_plow_h16"] = np.nan
    out["buf_level"] = p_low + buf_atr * atr14
    out["stop_level"] = p_low - stop_atr * atr14
    return out


def generate_signals(df, n_try, buf_atr, stop_atr):
    ind = indicators(df, n_try, buf_atr, stop_atr)
    idx = df.index
    hours = ind["hour"]
    sess = ind["sess"]
    p_low = ind["p_low"]
    buf_level = ind["buf_level"]
    stop_level = ind["stop_level"]

    close = df["close"]
    low = df["low"]

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    # Para cada sesion determinamos: hubo barrido en hour=16 (low(16) < p_low de esa sesion)?
    # luego entrada en el primer cierre valido entre hour=16 y hour=18 (si n_try=2) que
    # supere buf_level, una sola vez por sesion.
    sessions = sess.drop_duplicates().tolist()

    # Construir indices por sesion y hora para acceso rapido
    df_idx = pd.DataFrame({"sess": sess, "hour": hours}, index=idx)

    in_position = False
    entry_sess = None
    stop_hit = False

    for i, ts in enumerate(idx):
        h = hours.iloc[i]
        s = sess.iloc[i]
        pl = p_low.iloc[i]

        # Gestion de salida si hay posicion abierta
        if in_position:
            # stop intrabar: si low de la barra actual perfora stop_level de la sesion de entrada
            if not np.isnan(stop_lvl_active) and low.iloc[i] < stop_lvl_active:
                exits.iloc[i] = True
                in_position = False
                entry_sess = None
                continue
            # salida programada al cierre de hour=20 de la sesion de entrada
            if s == entry_sess and h == 20:
                exits.iloc[i] = True
                in_position = False
                entry_sess = None
                continue
            # seguridad: nunca mantener a hour=22 ni sesion siguiente
            if s != entry_sess or h == 22:
                exits.iloc[i] = True
                in_position = False
                entry_sess = None
                continue

        if in_position:
            continue

        if np.isnan(pl):
            continue

        # Determinar si esta sesion tuvo barrido confirmado en hour=16
        if h == 16:
            swept = low.iloc[i] < pl
            # guardamos estado de barrido para esta sesion usando variable local
            swept_flag = swept
            # intento de entrada n_try=1 en el cierre de hour=16
            if swept_flag and close.iloc[i] > buf_level.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_sess = s
                stop_lvl_active = stop_level.iloc[i]
            # guardar flag de barrido para posible segundo intento en hour=18
            last_swept_sess = s if swept_flag else None
        elif h == 18 and n_try == 2:
            # segundo intento: requiere que la MISMA sesion haya tenido barrido en hour=16
            if last_swept_sess == s and close.iloc[i] > buf_level.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_sess = s
                stop_lvl_active = stop_level.iloc[i]

    return entries, exits