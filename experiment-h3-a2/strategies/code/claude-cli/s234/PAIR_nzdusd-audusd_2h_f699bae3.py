import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (60, 300, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana_larga, umbral_z, umbral_salida, hold_max):
    # df_a = nzdusd (pata primera), df_b = audusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b

    media = ratio.rolling(ventana_larga, min_periods=ventana_larga).mean()
    # usamos el valor de la barra previa para media/desv, evitando sesgo intrabarra
    media_prev = media.shift(1)
    desv = ratio.rolling(ventana_larga, min_periods=ventana_larga).std()
    desv_prev = desv.shift(1)

    z = (ratio - media_prev) / desv_prev

    rango_a = (df_a["high"] - df_a["low"]) / df_a["close"].shift(1)
    rango_b = (df_b["high"] - df_b["low"]) / df_b["close"].shift(1)
    rango_a_prev = rango_a.shift(1)
    rango_b_prev = rango_b.shift(1)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media_larga"] = media_prev
    out["desv_larga"] = desv_prev
    out["z"] = z
    out["rango_a_prev"] = rango_a_prev
    out["rango_b_prev"] = rango_b_prev
    out["kiwi_domina"] = rango_a_prev > rango_b_prev

    return out


def generate_signals(df_a, df_b, ventana_larga, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, umbral_z, umbral_salida, hold_max)

    z = ind["z"]
    kiwi_domina = ind["kiwi_domina"].fillna(False)

    valido = z.notna()

    cond_largo = valido & (z < -umbral_z) & kiwi_domina
    cond_corto = valido & (z > umbral_z) & kiwi_domina

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_largo_vals = cond_largo.values
    cond_corto_vals = cond_corto.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if cond_largo_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if (zi > -umbral_salida) or (barras_en_pos >= hold_max):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (zi < umbral_salida) or (barras_en_pos >= hold_max):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto