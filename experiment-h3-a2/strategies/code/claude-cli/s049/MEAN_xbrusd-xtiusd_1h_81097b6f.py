import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "impulso_min": (0.2, 1.5, "float"),
    "barras_max": (10, 120, "int"),
    "umbral_stop": (2.5, 5.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, impulso_min, barras_max, umbral_stop):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv

    impulso_3 = zscore - zscore.shift(3)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["impulso_3"] = impulso_3

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, impulso_min, barras_max, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z, impulso_min, barras_max, umbral_stop)
    zscore = ind["zscore"]
    impulso_3 = ind["impulso_3"]

    z_prev = zscore.shift(1)

    estirado_abajo = zscore < -umbral_z
    estirado_arriba = zscore > umbral_z
    impulso_reciente = impulso_3.abs() >= impulso_min

    entradas_largo = estirado_abajo & impulso_reciente & zscore.notna() & impulso_3.notna()
    entradas_corto = estirado_arriba & impulso_reciente & zscore.notna() & impulso_3.notna()

    # Exclusividad por construcción: no pueden darse ambas a la vez porque
    # zscore no puede ser simultáneamente < -umbral_z y > umbral_z.

    cruce_a_cero = (z_prev < 0) & (zscore >= 0) | (z_prev > 0) & (zscore <= 0)
    stop_largo = zscore <= -umbral_stop
    stop_corto = zscore >= umbral_stop

    salidas_largo = (cruce_a_cero | stop_largo) & zscore.notna()
    salidas_corto = (cruce_a_cero | stop_corto) & zscore.notna()

    # Salida forzada por tiempo: cuenta barras desde la última entrada en
    # cada dirección usando únicamente información pasada (sin mirar al futuro).
    barras_desde_largo = np.zeros(len(zscore), dtype=float)
    barras_desde_corto = np.zeros(len(zscore), dtype=float)

    en_largo = False
    en_corto = False
    contador_largo = 0
    contador_corto = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = salidas_largo.to_numpy()
    salidas_corto_arr = salidas_corto.to_numpy()

    forzar_largo = np.zeros(len(zscore), dtype=bool)
    forzar_corto = np.zeros(len(zscore), dtype=bool)

    for i in range(len(zscore)):
        if en_largo:
            contador_largo += 1
            if contador_largo >= barras_max:
                forzar_largo[i] = True
        if en_corto:
            contador_corto += 1
            if contador_corto >= barras_max:
                forzar_corto[i] = True

        if en_largo and (salidas_largo_arr[i] or forzar_largo[i]):
            en_largo = False
            contador_largo = 0
        if en_corto and (salidas_corto_arr[i] or forzar_corto[i]):
            en_corto = False
            contador_corto = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                contador_largo = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                contador_corto = 0

    salidas_largo_final = salidas_largo_arr | forzar_largo
    salidas_corto_final = salidas_corto_arr | forzar_corto

    salidas_largo = pd.Series(salidas_largo_final, index=zscore.index)
    salidas_corto = pd.Series(salidas_corto_final, index=zscore.index)

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto