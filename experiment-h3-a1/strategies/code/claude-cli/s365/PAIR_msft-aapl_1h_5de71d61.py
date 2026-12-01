import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.5, "float"),
    "min_disloc": (0.001, 0.02, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_disloc, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv.replace(0, np.nan)
    disloc = (r - media).abs()

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["disloc"] = disloc

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_disloc, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_disloc, hold_max)
    z = ind["z"]
    disloc = ind["disloc"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & disloc.notna()

    cond_entrada_largo = valid & (z < -umbral_z_entrada) & (disloc > min_disloc)
    cond_entrada_corto = valid & (z > umbral_z_entrada) & (disloc > min_disloc)
    cond_salida_z = valid & (z.abs() < umbral_z_salida)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    disloc_vals = disloc.values
    valid_vals = valid.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                barras_en_pos += 1
            continue

        zi = z_vals[i]
        di = disloc_vals[i]

        if position == 0:
            if zi < -umbral_z_entrada and di > min_disloc:
                el[i] = True
                position = 1
                barras_en_pos = 0
            elif zi > umbral_z_entrada and di > min_disloc:
                ec[i] = True
                position = -1
                barras_en_pos = 0
        elif position == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_z_salida or barras_en_pos >= hold_max:
                sl[i] = True
                position = 0
                barras_en_pos = 0
        elif position == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_z_salida or barras_en_pos >= hold_max:
                sc[i] = True
                position = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto