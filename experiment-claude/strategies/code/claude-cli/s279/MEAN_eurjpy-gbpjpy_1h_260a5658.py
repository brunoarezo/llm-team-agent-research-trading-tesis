import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "disloc_n": (3, 30, "int"),
    "disloc_mult": (1.2, 4.0, "float"),
}


def _spread_stats(df_a, df_b, ventana):
    r = np.log(df_a["close"] / df_b["close"])
    media = r.rolling(ventana, min_periods=ventana).mean()
    sigma = r.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (r - media) / sigma
    return r, media, sigma, z


def indicators(df_a, df_b, ventana, z_entry, z_exit, disloc_n, disloc_mult):
    r, media, sigma, z = _spread_stats(df_a, df_b, ventana)

    ret_a = df_a["close"].pct_change(disloc_n).abs()
    ret_b = df_b["close"].pct_change(disloc_n).abs()

    eps = 1e-12
    idio_a_sobre_b = ret_a / (ret_b + eps)
    idio_b_sobre_a = ret_b / (ret_a + eps)
    idiosincratico = (idio_a_sobre_b >= disloc_mult) | (idio_b_sobre_a >= disloc_mult)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = r
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["ret_a_n"] = ret_a
    out["ret_b_n"] = ret_b
    out["idiosincratico"] = idiosincratico
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, disloc_n, disloc_mult):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, disloc_n, disloc_mult)
    z = ind["z"]
    idio = ind["idiosincratico"].fillna(False)

    valid = z.notna()

    largo_cond = (z < -z_entry) & idio & valid
    corto_cond = (z > z_entry) & idio & valid
    salida_cond = (z.abs() < z_exit) & valid

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    # hold_max fijo derivado de disloc_n y ventana para no exceder 5 parámetros libres:
    # se usa un múltiplo de la ventana de lookback como límite temporal razonable,
    # pero como debe ser ajustable y cada parámetro debe mover señales, lo fijamos
    # a un valor derivado determinista (no libre) de ventana.
    hold_max = max(int(ventana), 1)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    z_vals = z.values
    largo_vals = largo_cond.values
    corto_vals = corto_cond.values
    salida_vals = salida_cond.values
    valid_vals = valid.values

    el = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        if posicion == 1:
            barras_en_posicion += 1
            if salida_vals[i] or barras_en_posicion >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if salida_vals[i] or barras_en_posicion >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if largo_vals[i] and not corto_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif corto_vals[i] and not largo_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto