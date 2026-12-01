import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (30, 180, "int"),
    "umbral_entrada": (1.2, 3.2, "float"),
    "umbral_salida": (0.2, 1.2, "float"),
    "max_barras": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    delta_z_3 = (z - z.shift(3)).abs()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["delta_z_3barras"] = delta_z_3
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras)
    z = ind["z"]
    delta_z_3 = ind["delta_z_3barras"]

    umbral_invalidacion = umbral_entrada + 1.8

    valid = z.notna() & delta_z_3.notna()

    divergencia_reciente = delta_z_3 > 1.2

    entradas_largo = valid & divergencia_reciente & (z < -umbral_entrada)
    entradas_corto = valid & divergencia_reciente & (z > umbral_entrada)

    # Salidas por reversión a la media
    salida_por_reversion_largo = z >= -umbral_salida
    salida_por_reversion_corto = z <= umbral_salida

    # Invalidación: la divergencia se ha vuelto extrema (rotación sostenida)
    invalidacion_largo = z < -umbral_invalidacion
    invalidacion_corto = z > umbral_invalidacion

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    entradas_largo_arr = entradas_largo.values
    entradas_corto_arr = entradas_corto.values
    salida_rev_largo_arr = salida_por_reversion_largo.values
    salida_rev_corto_arr = salida_por_reversion_corto.values
    inval_largo_arr = invalidacion_largo.values
    inval_corto_arr = invalidacion_corto.values
    valid_arr = valid.values

    sal_largo_out = np.zeros(n, dtype=bool)
    sal_corto_out = np.zeros(n, dtype=bool)
    ent_largo_out = np.zeros(n, dtype=bool)
    ent_corto_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            continue

        if en_largo:
            barras_en_pos += 1
            if salida_rev_largo_arr[i] or inval_largo_arr[i] or barras_en_pos >= max_barras:
                sal_largo_out[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salida_rev_corto_arr[i] or inval_corto_arr[i] or barras_en_pos >= max_barras:
                sal_corto_out[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                ent_largo_out[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                ent_corto_out[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(ent_largo_out, index=idx)
    salidas_largo_final = pd.Series(sal_largo_out, index=idx)
    entradas_corto_final = pd.Series(ent_corto_out, index=idx)
    salidas_corto_final = pd.Series(sal_corto_out, index=idx)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final