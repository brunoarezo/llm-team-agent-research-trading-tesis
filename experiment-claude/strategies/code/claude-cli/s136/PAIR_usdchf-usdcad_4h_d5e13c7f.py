import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "min_disp_pct": (5.0, 60.0, "float"),
    "hold_max": (5, 120, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, min_disp_pct, hold_max):
    spread, media, desv, z = _spread_stats(df_a, df_b, ventana)

    ventana_larga = max(ventana * 5, ventana + 1)
    disp_percentil = desv.rolling(window=ventana_larga, min_periods=ventana_larga).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["disp_percentil"] = disp_percentil
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    out["min_disp_pct"] = min_disp_pct
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, min_disp_pct, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, min_disp_pct, hold_max)
    z = ind["z"]
    disp_ok = ind["disp_percentil"] > min_disp_pct

    valido = z.notna() & disp_ok

    entradas_largo = valido & (z < -umbral_z)
    entradas_corto = valido & (z > umbral_z)

    # Exclusividad por construcción: z no puede ser simultáneamente
    # menor que -umbral_z y mayor que +umbral_z (umbral_z > 0).

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_values = z.values
    entradas_largo_values = entradas_largo.values
    entradas_corto_values = entradas_corto.values

    for i in range(n):
        zi = z_values[i]
        salida_por_z = (not np.isnan(zi)) and (abs(zi) < umbral_salida)

        if en_posicion == 1:
            barras_en_pos += 1
            if salida_por_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_posicion = 0
                barras_en_pos = 0
        elif en_posicion == -1:
            barras_en_pos += 1
            if salida_por_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_posicion = 0
                barras_en_pos = 0

        if en_posicion == 0:
            if entradas_largo_values[i]:
                en_posicion = 1
                barras_en_pos = 0
            elif entradas_corto_values[i]:
                en_posicion = -1
                barras_en_pos = 0

    # Las entradas solo deben considerarse válidas cuando efectivamente
    # se está plano; se recalculan a partir de la simulación de estado
    # para mantener coherencia con las salidas basadas en hold_max.
    entradas_largo_final = pd.Series(False, index=df_a.index)
    entradas_corto_final = pd.Series(False, index=df_a.index)

    en_posicion = 0
    barras_en_pos = 0
    for i in range(n):
        zi = z_values[i]
        salida_por_z = (not np.isnan(zi)) and (abs(zi) < umbral_salida)

        if en_posicion == 1:
            barras_en_pos += 1
            if salida_por_z or barras_en_pos >= hold_max:
                en_posicion = 0
                barras_en_pos = 0
        elif en_posicion == -1:
            barras_en_pos += 1
            if salida_por_z or barras_en_pos >= hold_max:
                en_posicion = 0
                barras_en_pos = 0

        if en_posicion == 0:
            if entradas_largo_values[i]:
                entradas_largo_final.iloc[i] = True
                en_posicion = 1
                barras_en_pos = 0
            elif entradas_corto_values[i]:
                entradas_corto_final.iloc[i] = True
                en_posicion = -1
                barras_en_pos = 0

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto