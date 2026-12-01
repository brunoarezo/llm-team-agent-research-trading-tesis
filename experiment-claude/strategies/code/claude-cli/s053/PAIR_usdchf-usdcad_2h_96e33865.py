import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.2, "float"),
    "hold_max": (10, 120, "int"),
    "vol_lookback_mult": (2, 8, "int"),
}


def _spread_stats(df_a, df_b, ventana, vol_lookback_mult):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion

    vol_lookback = ventana * vol_lookback_mult
    desviacion_mediana = desviacion.rolling(vol_lookback, min_periods=vol_lookback).median()

    return spread, media, desviacion, z, desviacion_mediana


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_lookback_mult):
    spread, media, desviacion, z, desviacion_mediana = _spread_stats(
        df_a, df_b, ventana, vol_lookback_mult
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["desviacion_mediana"] = desviacion_mediana
    out["vol_valida"] = desviacion > desviacion_mediana
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_lookback_mult):
    spread, media, desviacion, z, desviacion_mediana = _spread_stats(
        df_a, df_b, ventana, vol_lookback_mult
    )

    z_prev = z.shift(1)
    vol_valida = desviacion > desviacion_mediana

    cruce_abajo = (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruce_arriba = (z > umbral_entrada) & (z_prev <= umbral_entrada)

    valido = vol_valida & z.notna() & z_prev.notna() & desviacion_mediana.notna()

    entradas_largo = (cruce_abajo & valido).fillna(False)
    entradas_corto = (cruce_arriba & valido).fillna(False)

    # Aseguramos exclusividad mutua (no deberían solaparse, pero por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_por_z = (z.abs() < umbral_salida).fillna(False)

    n = len(df_a)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_z_arr = salidas_por_z.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if salidas_z_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salidas_z_arr[i] or barras_en_pos >= hold_max:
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