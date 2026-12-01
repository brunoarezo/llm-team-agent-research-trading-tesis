import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "ratio_tics": (1.05, 2.5, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, ratio_tics, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    media_r = r.rolling(ventana, min_periods=ventana).mean()
    desv_r = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media_r) / desv_r

    media_vol_a = vol_a.rolling(ventana, min_periods=ventana).mean()
    media_vol_b = vol_b.rolling(ventana, min_periods=ventana).mean()

    actividad_a = vol_a / media_vol_a
    actividad_b = vol_b / media_vol_b

    # ratio de actividad relativa: >1 significa que A está más "impaciente" que B
    ratio_actividad = actividad_a / actividad_b

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media_r"] = media_r
    out["desv_r"] = desv_r
    out["z"] = z
    out["actividad_a"] = actividad_a
    out["actividad_b"] = actividad_b
    out["ratio_actividad"] = ratio_actividad
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ratio_tics, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, ratio_tics, z_salida, hold_max)
    z = ind["z"]
    ratio_actividad = ind["ratio_actividad"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    ratio_vals = ratio_actividad.to_numpy()

    valid = ~np.isnan(z_vals) & ~np.isnan(ratio_vals)

    # Spread barato (largo el spread): z muy negativo y AUD mostrando actividad
    # anormalmente alta frente a NZD (flujo impaciente vendiendo AUD).
    cond_largo_raw = valid & (z_vals < -umbral_z) & (ratio_vals > ratio_tics)

    # Spread caro (corto el spread): z muy positivo y NZD mostrando actividad
    # anormalmente alta frente a AUD (flujo impaciente vendiendo NZD, empujando
    # el spread al alza de forma mecánica).
    cond_corto_raw = valid & (z_vals > umbral_z) & (ratio_vals < (1.0 / ratio_tics))

    cond_salida_z = valid & (np.abs(z_vals) < z_salida)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        if en_largo:
            barras_en_pos += 1
            if cond_salida_z[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cond_salida_z[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if cond_largo_raw[i]:
                entradas_largo_arr[i] = True
                en_largo = True
                barras_en_pos = 0
            elif cond_corto_raw[i]:
                entradas_corto_arr[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto