import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "velas_confirmacion": (2, 5, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, velas_confirmacion, hold_max):
    # df_a = audjpy, df_b = audusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)  # equivale a log(usdjpy)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desv

    delta = spread.diff()
    subiendo = delta > 0
    bajando = delta < 0

    racha_subida = subiendo.astype(int).groupby((~subiendo).cumsum()).cumsum()
    racha_bajada = bajando.astype(int).groupby((~bajando).cumsum()).cumsum()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["racha_subida"] = racha_subida
    out["racha_bajada"] = racha_bajada
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, velas_confirmacion, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, velas_confirmacion, hold_max)

    z = ind["zscore"]
    z_prev = z.shift(1)

    racha_bajada_prev = ind["racha_bajada"].shift(1)
    racha_subida_prev = ind["racha_subida"].shift(1)

    valido = z.notna() & z_prev.notna()

    cond_barato = (z <= -umbral_entrada) & (racha_bajada_prev >= velas_confirmacion)
    cond_caro = (z >= umbral_entrada) & (racha_subida_prev >= velas_confirmacion)

    entradas_largo = valido & cond_barato & (~cond_caro)
    entradas_corto = valido & cond_caro & (~cond_barato)

    # evitar ambigüedad simultánea (por seguridad, aunque son mutuamente excluyentes por signo de umbral)
    solapado = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & (~solapado)
    entradas_corto = entradas_corto & (~solapado)

    cruce_hacia_cero_desde_abajo = (z_prev <= -umbral_salida) & (z > -umbral_salida)
    cruce_hacia_cero_desde_arriba = (z_prev >= umbral_salida) & (z < umbral_salida)

    n = len(z)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_larga_z_arr = cruce_hacia_cero_desde_abajo.to_numpy()
    salida_corta_z_arr = cruce_hacia_cero_desde_arriba.to_numpy()
    valido_arr = valido.to_numpy()

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo, -1 = corto
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 1:
            barras_en_posicion += 1
            salir_por_z = valido_arr[i] and salida_larga_z_arr[i]
            salir_por_hold = barras_en_posicion >= hold_max
            if salir_por_z or salir_por_hold:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir_por_z = valido_arr[i] and salida_corta_z_arr[i]
            salir_por_hold = barras_en_posicion >= hold_max
            if salir_por_z or salir_por_hold:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_posicion = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_posicion = 0

    # anular entradas que no correspondan al estado real (ya filtradas por el bucle,
    # pero se recalculan las series de entrada solo donde efectivamente hubo cambio de estado)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_posicion = 0
    for i in range(n):
        if posicion == 1:
            barras_en_posicion += 1
            salir_por_z = valido_arr[i] and salida_larga_z_arr[i]
            salir_por_hold = barras_en_posicion >= hold_max
            if salir_por_z or salir_por_hold:
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir_por_z = valido_arr[i] and salida_corta_z_arr[i]
            salir_por_hold = barras_en_posicion >= hold_max
            if salir_por_z or salir_por_hold:
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                entradas_largo_final[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif entradas_corto_arr[i]:
                entradas_corto_final[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo_s = pd.Series(entradas_largo_final, index=df_a.index)
    salidas_largo_s = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto_s = pd.Series(entradas_corto_final, index=df_a.index)
    salidas_corto_s = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s