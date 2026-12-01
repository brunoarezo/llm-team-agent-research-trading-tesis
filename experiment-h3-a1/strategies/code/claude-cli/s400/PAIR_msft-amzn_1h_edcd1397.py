import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 0.8, "float"),
    "sigma_len": (10, 100, "int"),
    "hold_max": (2, 10, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _bar_pos_in_session(sess_id):
    return sess_id.groupby(sess_id).cumcount()


def _prev_session_close_ratio(ratio, sess_id):
    # Ratio del último cierre de la sesion anterior, propagado a toda la sesion actual.
    last_per_session = ratio.groupby(sess_id).last()
    # Para cada sesion, el ancla es el ultimo valor de la sesion anterior.
    anchor_by_session = last_per_session.shift(1)
    anchor = sess_id.map(anchor_by_session)
    return anchor


def indicators(df_a, df_b, z_entrada, z_salida, sigma_len, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index
    sess_id = _session_id(idx)

    ratio = np.log(close_a / close_b)
    ratio = ratio.reindex(idx)

    anchor = _prev_session_close_ratio(ratio, sess_id)

    bar_pos = _bar_pos_in_session(sess_id)
    bar_pos.index = idx

    ratio_diff = ratio.diff()
    sigma = ratio_diff.rolling(sigma_len, min_periods=sigma_len).std()

    dev = ratio - anchor
    z = dev / sigma

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["anchor"] = anchor
    out["sigma"] = sigma
    out["dev"] = dev
    out["z"] = z
    out["bar_pos_in_session"] = bar_pos
    out["session_id"] = sess_id.values
    return out


def generate_signals(df_a, df_b, z_entrada, z_salida, sigma_len, hold_max):
    ind = indicators(df_a, df_b, z_entrada, z_salida, sigma_len, hold_max)
    idx = ind.index

    z = ind["z"]
    bar_pos = ind["bar_pos_in_session"]
    sess_id = ind["session_id"]

    valid = z.notna() & ind["anchor"].notna() & (bar_pos > 0)

    entradas_largo = valid & (z < -z_entrada)
    entradas_corto = valid & (z > z_entrada)

    # Nunca ambas entradas a la vez (mutuamente excluyentes por construccion:
    # z < -z_entrada y z > z_entrada no pueden ser true simultaneamente).

    # Deteccion de fin de sesion: la barra es la ultima de su sesion si la
    # siguiente barra pertenece a una sesion distinta (o es la ultima barra global).
    sess_arr = np.asarray(sess_id)
    is_last_of_session = np.empty(len(sess_arr), dtype=bool)
    if len(sess_arr) > 0:
        is_last_of_session[:-1] = sess_arr[:-1] != sess_arr[1:]
        is_last_of_session[-1] = True
    is_last_of_session = pd.Series(is_last_of_session, index=idx)

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    in_long = False
    in_short = False
    bars_held = 0

    z_vals = z.values
    ent_long_vals = entradas_largo.values
    ent_short_vals = entradas_corto.values
    last_sess_vals = is_last_of_session.values
    sal_long_arr = np.zeros(len(idx), dtype=bool)
    sal_short_arr = np.zeros(len(idx), dtype=bool)
    ent_long_arr = ent_long_vals.copy()
    ent_short_arr = ent_short_vals.copy()

    for i in range(len(idx)):
        zi = z_vals[i]

        if in_long:
            bars_held += 1
            cond_cross = (not np.isnan(zi)) and (zi >= -z_salida)
            cond_hold = bars_held >= hold_max
            cond_session_end = last_sess_vals[i]
            if cond_cross or cond_hold or cond_session_end:
                sal_long_arr[i] = True
                in_long = False
                bars_held = 0
            # mientras en posicion no se abre nueva entrada
            ent_long_arr[i] = False
            ent_short_arr[i] = False
        elif in_short:
            bars_held += 1
            cond_cross = (not np.isnan(zi)) and (zi <= z_salida)
            cond_hold = bars_held >= hold_max
            cond_session_end = last_sess_vals[i]
            if cond_cross or cond_hold or cond_session_end:
                sal_short_arr[i] = True
                in_short = False
                bars_held = 0
            ent_long_arr[i] = False
            ent_short_arr[i] = False
        else:
            if ent_long_arr[i] and not last_sess_vals[i]:
                in_long = True
                bars_held = 0
            elif ent_short_arr[i] and not last_sess_vals[i]:
                in_short = True
                bars_held = 0
            else:
                ent_long_arr[i] = False
                ent_short_arr[i] = False

    entradas_largo = pd.Series(ent_long_arr, index=idx)
    entradas_corto = pd.Series(ent_short_arr, index=idx)
    salidas_largo = pd.Series(sal_long_arr, index=idx)
    salidas_corto = pd.Series(sal_short_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto