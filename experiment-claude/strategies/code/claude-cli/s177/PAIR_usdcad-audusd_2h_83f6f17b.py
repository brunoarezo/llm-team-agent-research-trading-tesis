import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a + log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion

    vol_percentil_bajo = desviacion.rolling(window=500, min_periods=ventana).quantile(0.25)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_percentil_bajo"] = vol_percentil_bajo
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, hold_max)

    z = ind["z"]
    desviacion = ind["desviacion"]
    vol_percentil_bajo = ind["vol_percentil_bajo"]

    valido = z.notna() & desviacion.notna() & vol_percentil_bajo.notna()
    residuo_suficiente = desviacion > vol_percentil_bajo

    entradas_largo = valido & residuo_suficiente & (z < -umbral_z)
    entradas_corto = valido & residuo_suficiente & (z > umbral_z)

    # Salida por reversión a la media
    salida_reversion_largo = valido & (z > -umbral_salida)
    salida_reversion_corto = valido & (z < umbral_salida)

    # Salida por ruptura de régimen (stop)
    salida_stop_largo = valido & (z < -umbral_stop)
    salida_stop_corto = valido & (z > umbral_stop)

    # Salida por tiempo: cuenta barras desde la última entrada de cada tipo,
    # usando únicamente información pasada (sin mirar al futuro).
    n = len(z)
    barras_desde_entrada_largo = np.full(n, np.nan)
    barras_desde_entrada_corto = np.full(n, np.nan)

    contador_largo = np.nan
    contador_corto = np.nan

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_stop_largo_arr = salida_stop_largo.to_numpy()
    salida_stop_corto_arr = salida_stop_corto.to_numpy()
    salida_reversion_largo_arr = salida_reversion_largo.to_numpy()
    salida_reversion_corto_arr = salida_reversion_corto.to_numpy()

    en_posicion_largo = False
    en_posicion_corto = False

    salida_tiempo_largo = np.zeros(n, dtype=bool)
    salida_tiempo_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        # Gestión posición larga
        if en_posicion_largo:
            contador_largo += 1
            if salida_reversion_largo_arr[i] or salida_stop_largo_arr[i]:
                en_posicion_largo = False
                contador_largo = np.nan
            elif contador_largo >= hold_max:
                salida_tiempo_largo[i] = True
                en_posicion_largo = False
                contador_largo = np.nan
        if (not en_posicion_largo) and entradas_largo_arr[i]:
            en_posicion_largo = True
            contador_largo = 0

        # Gestión posición corta
        if en_posicion_corto:
            contador_corto += 1
            if salida_reversion_corto_arr[i] or salida_stop_corto_arr[i]:
                en_posicion_corto = False
                contador_corto = np.nan
            elif contador_corto >= hold_max:
                salida_tiempo_corto[i] = True
                en_posicion_corto = False
                contador_corto = np.nan
        if (not en_posicion_corto) and entradas_corto_arr[i]:
            en_posicion_corto = True
            contador_corto = 0

    salida_tiempo_largo_s = pd.Series(salida_tiempo_largo, index=z.index)
    salida_tiempo_corto_s = pd.Series(salida_tiempo_corto, index=z.index)

    salidas_largo = salida_reversion_largo | salida_stop_largo | salida_tiempo_largo_s
    salidas_corto = salida_reversion_corto | salida_stop_corto | salida_tiempo_corto_s

    # Exclusividad: si ambas condiciones de entrada coincidieran (no debería
    # ocurrir por construcción de los umbrales), se anulan ambas.
    conflicto_entrada = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto_entrada
    entradas_corto = entradas_corto & ~conflicto_entrada

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto