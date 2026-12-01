import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 0.75, "float"),
    "vol_lookback": (20, 200, "int"),
    "max_bars": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, salida_z, vol_lookback, max_bars):
    spread = df_a["close"] - df_b["close"]
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    vol_actual = spread.rolling(window=vol_lookback, min_periods=vol_lookback).std()
    vol_mediana = vol_actual.rolling(window=vol_lookback, min_periods=vol_lookback).median()
    vol_activa = vol_actual > vol_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_actual"] = vol_actual
    out["vol_mediana"] = vol_mediana
    out["vol_activa"] = vol_activa
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_z, vol_lookback, max_bars):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_z, vol_lookback, max_bars)
    z = ind["z"]
    vol_activa = ind["vol_activa"].fillna(False)

    z_valido = z.notna()

    entradas_largo = (z < -umbral_z) & vol_activa & z_valido
    entradas_corto = (z > umbral_z) & vol_activa & z_valido

    # Salvaguarda de exclusividad mutua (no deberían solaparse por construcción,
    # ya que -umbral_z y +umbral_z no pueden cruzarse, pero se fuerza explícito)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = (z >= -salida_z) & z_valido
    salidas_corto = (z <= salida_z) & z_valido

    n = len(df_a)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = salidas_largo.to_numpy()
    salidas_corto_arr = salidas_corto.to_numpy()

    final_entradas_largo = np.zeros(n, dtype=bool)
    final_salidas_largo = np.zeros(n, dtype=bool)
    final_entradas_corto = np.zeros(n, dtype=bool)
    final_salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if entradas_largo_arr[i]:
                final_entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                final_entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if salidas_largo_arr[i] or barras_en_pos >= max_bars:
                final_salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salidas_corto_arr[i] or barras_en_pos >= max_bars:
                final_salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo_final = pd.Series(final_entradas_largo, index=df_a.index)
    salidas_largo_final = pd.Series(final_salidas_largo, index=df_a.index)
    entradas_corto_final = pd.Series(final_entradas_corto, index=df_a.index)
    salidas_corto_final = pd.Series(final_salidas_corto, index=df_a.index)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final