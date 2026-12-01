import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (4, 48, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    media_prev = media.shift(1)
    desv_prev = desv.shift(1)
    spread_prev = spread.shift(1)

    z = (spread_prev - media_prev) / desv_prev

    ret_a_prev = close_a.pct_change().shift(1)
    ret_b_prev = close_b.pct_change().shift(1)

    caida_conjunta = (ret_a_prev < 0) & (ret_b_prev < 0)
    subida_conjunta = (ret_a_prev > 0) & (ret_b_prev > 0)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_a_prev"] = ret_a_prev
    out["ret_b_prev"] = ret_b_prev
    out["caida_conjunta"] = caida_conjunta
    out["subida_conjunta"] = subida_conjunta

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras)
    z = ind["z"]
    caida_conjunta = ind["caida_conjunta"]
    subida_conjunta = ind["subida_conjunta"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna()

    entradas_largo_raw = z_valid & (z < -umbral_entrada) & caida_conjunta
    entradas_corto_raw = z_valid & (z > umbral_entrada) & subida_conjunta

    salir_por_z_largo = z_valid & (z.abs() < umbral_salida)
    salir_por_z_corto = z_valid & (z.abs() < umbral_salida)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    entrar_largo_vals = entradas_largo_raw.values
    entrar_corto_vals = entradas_corto_raw.values
    salir_z_largo_vals = salir_por_z_largo.values
    salir_z_corto_vals = salir_por_z_corto.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if salir_z_largo_vals[i] or barras_en_pos >= max_barras:
                sl[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salir_z_corto_vals[i] or barras_en_pos >= max_barras:
                sc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entrar_largo_vals[i]:
                el[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entrar_corto_vals[i]:
                ec[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto