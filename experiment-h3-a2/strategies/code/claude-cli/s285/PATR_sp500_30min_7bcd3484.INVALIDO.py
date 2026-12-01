import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_dia": (0.001, 0.010, "float"),
    "n_dias": (5, 40, "int"),
    "rango_mult": (0.5, 1.5, "float"),
    "stop_gap": (0.005, 0.030, "float"),
    "barras_sesion": (10, 16, "int"),
}


def _session_id(df):
    idx = pd.to_datetime(df.index)
    return pd.Series(idx.date, index=df.index)


def _session_position(df, barras_sesion):
    sess = _session_id(df)
    pos = sess.groupby(sess).cumcount()
    return sess, pos


def indicators(df, umbral_dia, n_dias, rango_mult, stop_gap, barras_sesion):
    sess, pos = _session_position(df, barras_sesion)

    open_sesion = df["open"].groupby(sess).transform("first")
    r_dia = df["close"] / open_sesion - 1.0

    high_hasta_ahora = df["high"].groupby(sess).cummax()
    low_hasta_ahora = df["low"].groupby(sess).cummin()
    rango_sesion = (high_hasta_ahora - low_hasta_ahora) / open_sesion

    es_ultima_barra = pos == (barras_sesion - 1)

    rango_cierre_sesion = rango_sesion.where(es_ultima_barra)
    rango_cierre_ffill = rango_cierre_sesion.ffill()
    rango_medio = rango_cierre_ffill.shift(1).rolling(n_dias, min_periods=n_dias).mean()

    out = pd.DataFrame(index=df.index)
    out["r_dia"] = r_dia
    out["rango_sesion"] = rango_sesion
    out["rango_medio"] = rango_medio
    out["es_ultima_barra"] = es_ultima_barra
    out["es_primera_barra"] = pos == 0
    out["umbral_dia"] = umbral_dia
    out["rango_mult"] = rango_mult
    return out


def generate_signals(df, umbral_dia, n_dias, rango_mult, stop_gap, barras_sesion):
    ind = indicators(df, umbral_dia, n_dias, rango_mult, stop_gap, barras_sesion)

    condicion_dia_bajista = ind["r_dia"] < -umbral_dia
    condicion_rango_amplio = ind["rango_sesion"] > (ind["rango_medio"] * rango_mult)

    entries = ind["es_ultima_barra"] & condicion_dia_bajista & condicion_rango_amplio
    entries = entries.fillna(False)

    exits = ind["es_primera_barra"].copy()
    exits = exits.fillna(False)

    # el stop de gap no añade una salida distinta a "primera barra": la salida
    # siempre ocurre en la primera barra de la sesión siguiente, tanto si hay
    # gap adverso como si no, por lo que ya queda cubierta por `exits` tal cual.

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits