import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (10, 100, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (3, 30, "int"),
}


def _bars_per_session(index):
    return index.to_series().groupby(index.date).cumcount()


def indicators(df_a, df_b, z_n, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a).diff()
    log_ret_b = np.log(close_b).diff()

    cum_ret_a = log_ret_a.rolling(z_n).sum()
    cum_ret_b = log_ret_b.rolling(z_n).sum()

    spread = cum_ret_a - cum_ret_b
    media = spread.rolling(z_n).mean()
    desv = spread.rolling(z_n).std()
    z = (spread - media) / desv

    bar_in_session = _bars_per_session(df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["cum_ret_a"] = cum_ret_a
    out["cum_ret_b"] = cum_ret_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["bar_in_session"] = bar_in_session
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, hold_max)
    z = ind["z"]
    bar_in_session = ind["bar_in_session"]

    close_a = df_a["close"]
    low_a = df_a["low"]
    close_b = df_b["close"]
    low_b = df_b["low"]

    not_first_bar = bar_in_session > 0

    # "sin extensión en curso": la barra actual no rompe agresivamente
    # su propio mínimo respecto al cierre (condición simétrica de no-extensión).
    no_extension_a = close_a >= low_a
    no_extension_b = close_b >= low_b
    no_extension = no_extension_a & no_extension_b

    valid = z.notna() & not_first_bar & no_extension

    entradas_largo = valid & (z < -z_in)
    entradas_corto = valid & (z > z_in)

    # exclusividad estricta
    entradas_largo = entradas_largo & ~entradas_corto

    exit_zscore = z.abs() < z_out

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    el_arr = entradas_largo.values
    ec_arr = entradas_corto.values
    ez_arr = exit_zscore.values
    sl_arr = np.zeros(n, dtype=bool)
    sc_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if bool(ez_arr[i]) or barras_en_pos >= hold_max:
                sl_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if bool(ez_arr[i]) or barras_en_pos >= hold_max:
                sc_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if bool(el_arr[i]):
                en_largo = True
                barras_en_pos = 0
            elif bool(ec_arr[i]):
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(sl_arr, index=idx)
    salidas_corto = pd.Series(sc_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto