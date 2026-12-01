import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.15, 0.6, "float"),
    "slope_max": (0.02, 0.3, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, slope_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) + np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv

    # Pendiente normalizada de la media móvil, en unidades de desviación por barra
    pendiente = (media - media.shift(ventana)) / ventana
    pendiente_norm = pendiente / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["pendiente_norm"] = pendiente_norm

    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, slope_max, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, slope_max, hold_max)

    z = ind["z"]
    pendiente_abs = ind["pendiente_norm"].abs()

    valido = z.notna() & pendiente_abs.notna()

    filtro_regimen = pendiente_abs < slope_max

    entradas_largo = (z < -z_in) & filtro_regimen & valido
    entradas_corto = (z > z_in) & filtro_regimen & valido

    n = len(df_a)
    idx = df_a.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_posicion = 0

    z_vals = z.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    valido_vals = valido.values

    sal_largo_vals = np.zeros(n, dtype=bool)
    sal_corto_vals = np.zeros(n, dtype=bool)
    ent_largo_final = np.zeros(n, dtype=bool)
    ent_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        v = valido_vals[i]

        salir_por_reversion = v and not math.isnan(zi) and abs(zi) < z_out
        salir_por_tiempo = barras_en_posicion >= hold_max

        if en_largo:
            barras_en_posicion += 1
            if salir_por_reversion or salir_por_tiempo:
                sal_largo_vals[i] = True
                en_largo = False
                barras_en_posicion = 0
        elif en_corto:
            barras_en_posicion += 1
            if salir_por_reversion or salir_por_tiempo:
                sal_corto_vals[i] = True
                en_corto = False
                barras_en_posicion = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                ent_largo_final[i] = True
                en_largo = True
                barras_en_posicion = 0
            elif entradas_corto_vals[i]:
                ent_corto_final[i] = True
                en_corto = True
                barras_en_posicion = 0

    entradas_largo_out = pd.Series(ent_largo_final, index=idx)
    salidas_largo_out = pd.Series(sal_largo_vals, index=idx)
    entradas_corto_out = pd.Series(ent_corto_final, index=idx)
    salidas_corto_out = pd.Series(sal_corto_vals, index=idx)

    return entradas_largo_out, salidas_largo_out, entradas_corto_out, salidas_corto_out