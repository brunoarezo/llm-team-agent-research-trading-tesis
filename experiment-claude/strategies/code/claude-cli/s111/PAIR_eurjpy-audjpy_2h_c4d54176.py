import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z.shift(1)

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    z_prev = ind["z_prev"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Cruces de entrada: spread barato -> largo spread; spread caro -> corto spread
    cruce_entrada_largo = (z < -umbral_z) & (z_prev >= -umbral_z)
    cruce_entrada_corto = (z > umbral_z) & (z_prev <= umbral_z)

    # Simulación secuencial de una sola posición para poder aplicar hold_max
    # y garantizar exclusividad y una única posición simultánea.
    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    cruce_l = cruce_entrada_largo.values
    cruce_c = cruce_entrada_corto.values

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if en_posicion != 0:
            barras_en_posicion += 1
            salir_por_reversion = (not math.isnan(zi)) and (abs(zi) <= umbral_salida)
            salir_por_tiempo = barras_en_posicion >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if en_posicion == 1:
                    sal_l[i] = True
                else:
                    sal_c[i] = True
                en_posicion = 0
                barras_en_posicion = 0
            continue

        # Plano: evaluar entrada (no simultánea, exclusiva)
        if cruce_l[i] and not cruce_c[i]:
            ent_l[i] = True
            en_posicion = 1
            barras_en_posicion = 0
        elif cruce_c[i] and not cruce_l[i]:
            ent_c[i] = True
            en_posicion = -1
            barras_en_posicion = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto