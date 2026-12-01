import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "ventana_disloc": (3, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def _rango_relativo(df, ventana_disloc):
    high_max = df["high"].rolling(window=ventana_disloc, min_periods=ventana_disloc).max()
    low_min = df["low"].rolling(window=ventana_disloc, min_periods=ventana_disloc).min()
    return (high_max - low_min) / df["close"]


def indicators(df_a, df_b, ventana, z_entrada, z_salida, ventana_disloc, hold_max):
    spread, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    rango_a = _rango_relativo(df_a, ventana_disloc)
    rango_b = _rango_relativo(df_b, ventana_disloc)

    ratio_a_sobre_b = rango_a / rango_b
    ratio_b_sobre_a = rango_b / rango_a

    sesion_activa_a = ratio_a_sobre_b >= 2.0
    sesion_activa_b = ratio_b_sobre_a >= 2.0

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    out["rango_rel_a"] = rango_a
    out["rango_rel_b"] = rango_b
    out["sesion_activa_a"] = sesion_activa_a
    out["sesion_activa_b"] = sesion_activa_b
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, ventana_disloc, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, ventana_disloc, hold_max)
    z = ind["zscore"]
    disloc_valida = (ind["sesion_activa_a"].fillna(False)) | (ind["sesion_activa_b"].fillna(False))

    valido = z.notna() & disloc_valida

    entradas_largo_raw = valido & (z < -z_entrada)
    entradas_corto_raw = valido & (z > z_entrada)

    salidas_z = z.abs() < z_salida

    idx = df_a.index
    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    el_arr = entradas_largo_raw.values
    ec_arr = entradas_corto_raw.values
    sal_arr = salidas_z.values
    z_valid = z.notna().values

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if sal_arr[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if sal_arr[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if el_arr[i] and z_valid[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif ec_arr[i] and z_valid[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto