import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (12, 220, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "n_barras_disloc": (1, 6, "int"),
    "umbral_salida": (0.0, 0.8, "float"),
    "hold_max": (4, 60, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, n_barras_disloc, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b

    media = ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desvio = ratio.rolling(window=ventana_z, min_periods=ventana_z).std()

    zscore = (ratio - media) / desvio.replace(0, np.nan)

    por_debajo = ratio < media
    por_encima = ratio > media

    racha_debajo = por_debajo.astype(int).groupby(
        (~por_debajo).cumsum()
    ).cumsum()
    racha_encima = por_encima.astype(int).groupby(
        (~por_encima).cumsum()
    ).cumsum()

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    out["racha_debajo"] = racha_debajo
    out["racha_encima"] = racha_encima

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, n_barras_disloc, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, n_barras_disloc, umbral_salida, hold_max)

    zscore = ind["zscore"]
    racha_debajo = ind["racha_debajo"]
    racha_encima = ind["racha_encima"]

    valido = zscore.notna()

    entradas_largo = valido & (zscore < -umbral_z) & (racha_debajo >= n_barras_disloc)
    entradas_corto = valido & (zscore > umbral_z) & (racha_encima >= n_barras_disloc)

    # Garantizar exclusividad mutua (por construcción ya lo son, pero se fuerza)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = zscore.values
    entrada_largo_vals = entradas_largo.values
    entrada_corto_vals = entradas_corto.values

    en_largo = False
    en_corto = False
    barras_desde_entrada = 0

    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]

        if en_largo:
            barras_desde_entrada += 1
            z_valido = not math.isnan(z)
            cruce_reversion = z_valido and (z >= -umbral_salida)
            if cruce_reversion or barras_desde_entrada >= hold_max:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_desde_entrada = 0

        elif en_corto:
            barras_desde_entrada += 1
            z_valido = not math.isnan(z)
            cruce_reversion = z_valido and (z <= umbral_salida)
            if cruce_reversion or barras_desde_entrada >= hold_max:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_desde_entrada = 0

        if not en_largo and not en_corto:
            if entrada_largo_vals[i]:
                en_largo = True
                barras_desde_entrada = 0
            elif entrada_corto_vals[i]:
                en_corto = True
                barras_desde_entrada = 0

    salidas_largo = pd.Series(salidas_largo_vals, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto