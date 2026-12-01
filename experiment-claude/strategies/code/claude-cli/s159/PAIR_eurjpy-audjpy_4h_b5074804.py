import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "umbral_pendiente": (0.05, 1.0, "float"),
}


def indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, umbral_pendiente):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = (log_a - log_b).reindex(df_a.index)

    media = r.rolling(window=lookback, min_periods=lookback).mean()
    desv = r.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    z = (r - media) / desv

    ventana_pendiente = max(int(lookback / 4), 2)
    pendiente = media.diff(ventana_pendiente) / ventana_pendiente

    umbral_deriva = umbral_pendiente * desv

    out = pd.DataFrame(
        {
            "residuo": r,
            "media": media,
            "desv": desv,
            "zscore": z,
            "pendiente_media": pendiente,
            "umbral_deriva": umbral_deriva,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_salida, hold_max, umbral_pendiente):
    ind = indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, umbral_pendiente)

    z = ind["zscore"]
    pendiente = ind["pendiente_media"]
    umbral_deriva = ind["umbral_deriva"]

    valido = z.notna() & pendiente.notna() & umbral_deriva.notna()

    filtro_no_deriva = pendiente.abs() < umbral_deriva

    entradas_largo = valido & filtro_no_deriva & (z < -z_entrada)
    entradas_corto = valido & filtro_no_deriva & (z > z_entrada)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    # Salida por reversión del z-score
    salida_z_largo = z.abs() < z_salida
    salida_z_corto = z.abs() < z_salida
    salida_z_largo = salida_z_largo.fillna(False)
    salida_z_corto = salida_z_corto.fillna(False)

    # Salida obligatoria por tiempo: se simula el conteo de barras desde
    # la última entrada válida en cada dirección, usando solo información
    # pasada (barras cerradas).
    n = len(df_a.index)
    barras_desde_entrada_largo = np.full(n, np.inf)
    barras_desde_entrada_corto = np.full(n, np.inf)

    contador_largo = np.inf
    contador_corto = np.inf

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()

    for i in range(n):
        if entradas_largo_arr[i]:
            contador_largo = 0
        elif np.isfinite(contador_largo):
            contador_largo += 1

        if entradas_corto_arr[i]:
            contador_corto = 0
        elif np.isfinite(contador_corto):
            contador_corto += 1

        barras_desde_entrada_largo[i] = contador_largo
        barras_desde_entrada_corto[i] = contador_corto

    salida_tiempo_largo = barras_desde_entrada_largo >= hold_max
    salida_tiempo_corto = barras_desde_entrada_corto >= hold_max

    salidas_largo = salida_z_largo | pd.Series(salida_tiempo_largo, index=df_a.index)
    salidas_corto = salida_z_corto | pd.Series(salida_tiempo_corto, index=df_a.index)

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Garantizar exclusividad estricta entre entrada larga y corta
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto