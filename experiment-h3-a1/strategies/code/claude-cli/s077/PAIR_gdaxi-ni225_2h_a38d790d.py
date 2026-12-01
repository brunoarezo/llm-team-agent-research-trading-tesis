import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (10, 80, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _residuo(df_a, df_b, ventana_z):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    ret_acum_a = ret_a.rolling(ventana_z, min_periods=ventana_z).sum()
    ret_acum_b = ret_b.rolling(ventana_z, min_periods=ventana_z).sum()

    idx = ret_acum_a.index.union(ret_acum_b.index)
    ret_acum_a = ret_acum_a.reindex(idx)
    ret_acum_b = ret_acum_b.reindex(idx)

    residuo = ret_acum_a - ret_acum_b
    return residuo, idx


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    residuo, idx = _residuo(df_a, df_b, ventana_z)

    media = residuo.rolling(ventana_z, min_periods=ventana_z).mean()
    desv = residuo.rolling(ventana_z, min_periods=ventana_z).std(ddof=0)
    desv_segura = desv.replace(0.0, np.nan)

    z = (residuo - media) / desv_segura

    vol_a = df_a["volume"].reindex(idx)
    vol_b = df_b["volume"].reindex(idx)
    ambas_sesiones = (vol_a > 0) & (vol_b > 0)

    out = pd.DataFrame(index=idx)
    out["residuo"] = residuo
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ambas_sesiones"] = ambas_sesiones
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max)
    idx = ind.index

    z = ind["z"]
    ambas = ind["ambas_sesiones"].fillna(False)
    z_valido = z.notna()

    entradas_largo = (z < -umbral_z) & z_valido & ambas
    entradas_corto = (z > umbral_z) & z_valido & ambas

    # Exclusividad estricta (por construcción no deberían solaparse, se fuerza igualmente)
    solapadas = entradas_largo & entradas_corto
    entradas_largo &= ~solapadas
    entradas_corto &= ~solapadas

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.to_numpy()
    ambas_vals = ambas.to_numpy()
    entra_largo_vals = entradas_largo.to_numpy()
    entra_corto_vals = entradas_corto.to_numpy()

    sale_largo_vals = np.zeros(len(idx), dtype=bool)
    sale_corto_vals = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zi = z_vals[i]
        z_ok = not (zi is None) and not (isinstance(zi, float) and math.isnan(zi))

        if en_largo:
            barras_en_pos += 1
            cierra = (z_ok and zi > -umbral_salida) or (barras_en_pos >= hold_max)
            if cierra:
                sale_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            cierra = (z_ok and zi < umbral_salida) or (barras_en_pos >= hold_max)
            if cierra:
                sale_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entra_largo_vals[i]:
                en_largo = True
                barras_en_pos = 0
            elif entra_corto_vals[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(sale_largo_vals, index=idx)
    salidas_corto = pd.Series(sale_corto_vals, index=idx)

    # No se puede entrar y salir del mismo lado en la misma barra de forma inconsistente,
    # y las cuatro series deben ser mutuamente excluyentes en cada barra.
    entradas_largo = entradas_largo & ~salidas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~salidas_corto & ~entradas_largo
    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto