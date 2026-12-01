import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desviacion

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["z_prev"] = z.shift(1)

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max)

    z = ind["z"]
    z_prev = ind["z_prev"]

    valido = z.notna() & z_prev.notna()

    # Giro: el residuo ha dejado de ampliarse
    # Barato (z muy negativo) y el z actual ya no es menor que el anterior -> deja de bajar
    giro_desde_barato = z >= z_prev
    # Caro (z muy positivo) y el z actual ya no es mayor que el anterior -> deja de subir
    giro_desde_caro = z <= z_prev

    entradas_largo = valido & (z < -umbral_z) & giro_desde_barato
    entradas_corto = valido & (z > umbral_z) & giro_desde_caro

    # Asegurar exclusividad mutua (por construcción no deberían solaparse,
    # pero se fuerza explícitamente por seguridad)
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapadas
    entradas_corto = entradas_corto & ~solapadas

    # Salidas por umbral de reversión: |z| cruza por debajo de umbral_salida_z
    cruce_salida = valido & (z.abs() < umbral_salida_z)

    # Conteo de barras en posición para aplicar hold_max, simulando el estado
    # de la posición de forma causal (sin mirar al futuro).
    n = len(z)
    en_largo = np.zeros(n, dtype=bool)
    en_corto = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    cruce_salida_arr = cruce_salida.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if cruce_salida_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cruce_salida_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto