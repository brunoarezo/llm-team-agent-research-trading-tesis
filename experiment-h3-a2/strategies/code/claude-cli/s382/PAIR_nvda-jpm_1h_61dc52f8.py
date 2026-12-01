import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 80, "int"),
    "ventana_actividad": (5, 60, "int"),
}


def _zscore_ratio(df_a, df_b, ventana):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_index, "close"]
    close_b = df_b.loc[common_index, "close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desvio = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desvio

    return common_index, close_a, close_b, ratio, media, desvio, z


def _actividad(df_a, df_b, common_index, ventana_actividad):
    high_a = df_a.loc[common_index, "high"]
    low_a = df_a.loc[common_index, "low"]
    close_a = df_a.loc[common_index, "close"]

    high_b = df_b.loc[common_index, "high"]
    low_b = df_b.loc[common_index, "low"]
    close_b = df_b.loc[common_index, "close"]

    rango_rel_a = (high_a - low_a) / close_a.shift(1)
    rango_rel_b = (high_b - low_b) / close_b.shift(1)

    suma_rango = rango_rel_a + rango_rel_b
    suma_rango_2barras = suma_rango + suma_rango.shift(1)

    mediana_reciente = suma_rango.rolling(
        window=ventana_actividad, min_periods=ventana_actividad
    ).median()

    expansion = suma_rango_2barras > mediana_reciente

    return suma_rango_2barras, mediana_reciente, expansion


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, ventana_actividad):
    common_index, close_a, close_b, ratio, media, desvio, z = _zscore_ratio(
        df_a, df_b, ventana
    )

    suma_rango_2barras, mediana_reciente, expansion = _actividad(
        df_a, df_b, common_index, ventana_actividad
    )

    out = pd.DataFrame(index=common_index)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["ratio"] = ratio
    out["media_ratio"] = media
    out["desvio_ratio"] = desvio
    out["zscore"] = z
    out["suma_rango_2barras"] = suma_rango_2barras
    out["mediana_rango_reciente"] = mediana_reciente
    out["expansion_actividad"] = expansion

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, ventana_actividad):
    ind = indicators(
        df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, ventana_actividad
    )

    z = ind["zscore"]
    expansion = ind["expansion_actividad"]

    n = len(ind)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    valido = z.notna() & expansion.notna()

    cruda_entrada_largo = valido & expansion & (z < -umbral_z_entrada)
    cruda_entrada_corto = valido & expansion & (z > umbral_z_entrada)

    posicion = 0
    barras_en_posicion = 0

    z_vals = z.values
    entrada_largo_cruda = cruda_entrada_largo.values
    entrada_corto_cruda = cruda_entrada_corto.values

    sal_largo = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)
    ent_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]

        if posicion == 1:
            barras_en_posicion += 1
            zv_valida = not np.isnan(zv)
            tiempo_agotado = barras_en_posicion >= hold_max
            cruce_salida = zv_valida and (zv >= -umbral_z_salida)
            if cruce_salida or tiempo_agotado:
                sal_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            zv_valida = not np.isnan(zv)
            tiempo_agotado = barras_en_posicion >= hold_max
            cruce_salida = zv_valida and (zv <= umbral_z_salida)
            if cruce_salida or tiempo_agotado:
                sal_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if entrada_largo_cruda[i]:
                ent_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif entrada_corto_cruda[i]:
                ent_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(ent_largo, index=ind.index)
    salidas_largo = pd.Series(sal_largo, index=ind.index)
    entradas_corto = pd.Series(ent_corto, index=ind.index)
    salidas_corto = pd.Series(sal_corto, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto