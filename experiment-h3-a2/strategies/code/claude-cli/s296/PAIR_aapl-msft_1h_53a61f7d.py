import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _compute_spread_z(df_a, df_b, ventana):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    z = (spread - media) / desv
    desv_mediana = desv.rolling(250).median()
    return spread, media, desv, z, desv_mediana


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    spread, media, desv, z, desv_mediana = _compute_spread_z(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana_250"] = desv_mediana
    out["dislocacion_activa"] = desv > desv_mediana
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    spread, media, desv, z, desv_mediana = _compute_spread_z(df_a, df_b, ventana)

    dislocacion_activa = (desv > desv_mediana).fillna(False)
    z_valid = z.notna()

    entradas_largo = (z < -z_entry) & dislocacion_activa & z_valid
    entradas_corto = (z > z_entry) & dislocacion_activa & z_valid

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    entradas_largo_vals = entradas_largo.values.copy()
    entradas_corto_vals = entradas_corto.values.copy()
    salidas_largo_vals = salidas_largo.values.copy()
    salidas_corto_vals = salidas_corto.values.copy()

    posicion = 0  # 1 = largo spread, -1 = corto spread, 0 = plano
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi) and zi >= -z_exit:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_pos = 0
            entradas_largo_vals[i] = False
            entradas_corto_vals[i] = False

        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi) and zi <= z_exit:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0
            entradas_largo_vals[i] = False
            entradas_corto_vals[i] = False

        else:
            if entradas_largo_vals[i] and entradas_corto_vals[i]:
                entradas_largo_vals[i] = False
                entradas_corto_vals[i] = False
            elif entradas_largo_vals[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_vals, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_vals, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto