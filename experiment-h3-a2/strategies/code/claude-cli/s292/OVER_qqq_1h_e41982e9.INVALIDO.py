import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (50, 300, "int"),
    "pos_max_rango": (0.20, 0.50, "float"),
    "caida_max": (0.02, 0.08, "float"),
    "hold_max": (2, 12, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, ma_largo, pos_max_rango, caida_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sess = _session_id(df.index)

    sess_high = high.groupby(sess).cummax()
    sess_low = low.groupby(sess).cummin()
    sess_open = close.groupby(sess).transform("first").where(False)
    sess_open_vals = df["open"].groupby(sess).cummax() * 0  # placeholder, replaced below

    # apertura real de la sesion: primer open de cada dia
    open_first = df["open"].groupby(sess).transform(lambda s: s.iloc[0])

    rango_sesion = sess_high - sess_low
    pos_en_rango = (close - sess_low) / rango_sesion.replace(0, np.nan)

    ret_sesion = (close - open_first) / open_first

    ma_larga = close.rolling(ma_largo, min_periods=ma_largo).mean()

    # marca de última barra de la sesión: la siguiente barra pertenece a otra sesión
    next_sess = sess.shift(-1)
    es_ultima_barra = (sess != next_sess).fillna(True)

    # marca de primera barra de la sesión (para la salida)
    prev_sess = sess.shift(1)
    es_primera_barra = (sess != prev_sess)

    out = pd.DataFrame(index=df.index)
    out["pos_en_rango"] = pos_en_rango
    out["ret_sesion"] = ret_sesion
    out["ma_larga"] = ma_larga
    out["close_sobre_ma"] = close - ma_larga
    out["es_ultima_barra"] = es_ultima_barra
    out["es_primera_barra"] = es_primera_barra
    return out


def generate_signals(df, ma_largo, pos_max_rango, caida_max, hold_max):
    ind = indicators(df, ma_largo, pos_max_rango, caida_max, hold_max)

    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_entrada_base = (
        ind["es_ultima_barra"]
        & (ind["pos_en_rango"] <= pos_max_rango)
        & (ind["close_sobre_ma"] > 0)
        & (ind["ret_sesion"] < 0)
        & (ind["ret_sesion"] > -caida_max)
        & ind["ma_larga"].notna()
        & ind["pos_en_rango"].notna()
    )

    es_primera = ind["es_primera_barra"].to_numpy()
    cond_entrada = cond_entrada_base.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    idx_entrada = -1

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_por_primera_barra = (i > idx_entrada) and es_primera[i]
            salida_por_hold_max = barras_en_posicion >= hold_max
            if salida_por_primera_barra or salida_por_hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                idx_entrada = -1
                continue

        if not en_posicion and cond_entrada[i]:
            entries_arr[i] = True
            en_posicion = True
            barras_en_posicion = 0
            idx_entrada = i

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits