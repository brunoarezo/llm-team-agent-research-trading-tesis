import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _residuo(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a + log_b
    return r


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    r = _residuo(df_a, df_b)

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv

    ventana_disp = int(4 * ventana)
    mediana_disp = desv.rolling(window=ventana_disp, min_periods=ventana_disp).median()
    filtro_disp = desv > mediana_disp

    out = pd.DataFrame(index=r.index)
    out["residuo"] = r
    out["media"] = media
    out["desviacion"] = desv
    out["z"] = z
    out["mediana_dispersion"] = mediana_disp
    out["filtro_dispersion"] = filtro_disp

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)

    z = ind["z"]
    filtro = ind["filtro_dispersion"].fillna(False)

    z_valido = z.notna()

    entradas_largo = (z < -umbral_z) & filtro & z_valido
    entradas_corto = (z > umbral_z) & filtro & z_valido

    salidas_por_z = (z.abs() < umbral_salida) & z_valido

    n = len(z)
    idx = z.index

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    sal_largo = pd.Series(False, index=idx)
    sal_corto = pd.Series(False, index=idx)
    ent_largo_final = pd.Series(False, index=idx)
    ent_corto_final = pd.Series(False, index=idx)

    for i in range(n):
        salir_z = bool(salidas_por_z.iloc[i]) if not pd.isna(salidas_por_z.iloc[i]) else False

        if en_largo:
            barras_en_pos += 1
            if salir_z or barras_en_pos >= hold_max:
                sal_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salir_z or barras_en_pos >= hold_max:
                sal_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if bool(entradas_largo.iloc[i]):
                ent_largo_final.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif bool(entradas_corto.iloc[i]):
                ent_corto_final.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return ent_largo_final, sal_largo, ent_corto_final, sal_corto