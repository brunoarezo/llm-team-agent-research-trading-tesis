import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_umbral": (0.5, 3.0, "float"),
    "q_rango": (0.1, 0.5, "float"),
    "hold_max": (3, 20, "int"),
    "barras_sesion": (5, 9, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, n_vol, k_umbral, q_rango, hold_max, barras_sesion):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol_n = ret.rolling(n_vol, min_periods=n_vol).std()

    sess = _session_id(df.index)
    pos_en_sesion = sess.groupby(sess.values).cumcount() + 1
    pos_en_sesion.index = df.index

    high_acum = high.groupby(sess.values).cummax()
    low_acum = low.groupby(sess.values).cummin()
    rango_acum = (high_acum - low_acum).replace(0, np.nan)
    pos_rel_rango = (close - low_acum) / rango_acum

    es_penultima = (pos_en_sesion == (barras_sesion - 1))
    es_ultima = (pos_en_sesion == barras_sesion)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_n"] = vol_n
    out["pos_en_sesion"] = pos_en_sesion
    out["pos_rel_rango"] = pos_rel_rango
    out["es_penultima"] = es_penultima
    out["es_ultima"] = es_ultima
    out["q_rango"] = q_rango
    out["k_umbral"] = k_umbral
    out["sesion_id"] = sess.values
    out["low_acum"] = low_acum
    return out


def generate_signals(df, n_vol, k_umbral, q_rango, hold_max, barras_sesion):
    ind = indicators(df, n_vol, k_umbral, q_rango, hold_max, barras_sesion)
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    debilidad_idiosincratica = (
        ind["es_penultima"]
        & (ind["pos_rel_rango"] <= q_rango)
        & (ind["ret"] < 0)
        & (ind["ret"].abs() > k_umbral * ind["vol_n"])
    )

    senal_entrada_prevista = debilidad_idiosincratica.shift(1).fillna(False) & ind["es_ultima"]

    en_posicion = False
    barras_en_pos = 0
    close_entrada = None
    low_sesion_entrada = None
    barras_desde_entrada_sesion = 0

    sesion_vals = ind["sesion_id"].values
    es_ultima_vals = ind["es_ultima"].values
    low_acum_vals = ind["low_acum"].values
    close_vals = close.values
    senal_vals = senal_entrada_prevista.values

    for i in range(n):
        if not en_posicion:
            if senal_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                close_entrada = close_vals[i]
                low_sesion_entrada = low_acum_vals[i]
                barras_en_pos = 0
                barras_desde_entrada_sesion = 0
        else:
            barras_en_pos += 1
            if es_ultima_vals[i]:
                barras_desde_entrada_sesion += 1

            stop_hit = close_vals[i] < low_sesion_entrada
            objetivo = es_ultima_vals[i] and (close_vals[i] > close_entrada)
            limite_hold = barras_desde_entrada_sesion >= hold_max

            if stop_hit or objetivo or limite_hold:
                exits.iloc[i] = True
                en_posicion = False
                close_entrada = None
                low_sesion_entrada = None
                barras_en_pos = 0
                barras_desde_entrada_sesion = 0

    return entries, exits