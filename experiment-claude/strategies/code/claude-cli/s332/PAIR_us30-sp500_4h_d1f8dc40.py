import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    ventana_larga = ventana * 4
    desv_larga = spread.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    z = (spread - media) / desv

    return spread, media, desv, desv_larga, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    spread, media, desv, desv_larga, z = _spread_zscore(df_a, df_b, ventana)

    k_vol = 1.2
    estacionario = desv < (k_vol * desv_larga)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["desv_spread_larga"] = desv_larga
    out["z"] = z
    out["estacionario"] = estacionario
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["umbral_stop"] = umbral_stop

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    spread, media, desv, desv_larga, z = _spread_zscore(df_a, df_b, ventana)

    k_vol = 1.2
    estacionario = desv < (k_vol * desv_larga)

    valido = z.notna() & desv_larga.notna() & estacionario

    entradas_largo = valido & (z < -umbral_entrada)
    entradas_corto = valido & (z > umbral_entrada)

    # Exclusividad estricta entre las cuatro señales
    entradas_largo = entradas_largo & ~entradas_corto

    condicion_salida_normal = z.abs() < umbral_salida
    condicion_salida_stop = z.abs() > umbral_stop

    salidas_largo = z.notna() & (condicion_salida_normal | condicion_salida_stop)
    salidas_corto = z.notna() & (condicion_salida_normal | condicion_salida_stop)

    # Gestión del límite de barras en posición: se simula el conteo de barras
    # desde la última entrada activa para cada lado, usando solo información pasada.
    n = len(z)
    idx = z.index

    barras_desde_entrada_largo = np.full(n, np.inf)
    barras_desde_entrada_corto = np.full(n, np.inf)

    contador_largo = np.inf
    contador_corto = np.inf

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = salidas_largo.to_numpy()
    salidas_corto_arr = salidas_corto.to_numpy()

    for i in range(n):
        if entradas_largo_arr[i]:
            contador_largo = 0
        elif salidas_largo_arr[i]:
            contador_largo = np.inf
        elif np.isfinite(contador_largo):
            contador_largo += 1
        barras_desde_entrada_largo[i] = contador_largo

        if entradas_corto_arr[i]:
            contador_corto = 0
        elif salidas_corto_arr[i]:
            contador_corto = np.inf
        elif np.isfinite(contador_corto):
            contador_corto += 1
        barras_desde_entrada_corto[i] = contador_corto

    salida_por_tiempo_largo = barras_desde_entrada_largo >= hold_max
    salida_por_tiempo_corto = barras_desde_entrada_corto >= hold_max

    salidas_largo = salidas_largo | pd.Series(salida_por_tiempo_largo, index=idx)
    salidas_corto = salidas_corto | pd.Series(salida_por_tiempo_corto, index=idx)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto