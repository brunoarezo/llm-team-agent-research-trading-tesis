import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_zscore(df_a, df_b, n_z):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=n_z, min_periods=n_z).mean()
    desv = spread.rolling(window=n_z, min_periods=n_z).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return common_idx, spread, media, desv, z


def indicators(df_a, df_b, n_z, umbral_z, umbral_salida, hold_max):
    common_idx, spread, media, desv, z = _spread_zscore(df_a, df_b, n_z)

    z_prev = z.shift(1)
    z_diff = z - z_prev

    out = pd.DataFrame(index=common_idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["z_prev"] = z_prev
    out["z_diff"] = z_diff

    return out


def generate_signals(df_a, df_b, n_z, umbral_z, umbral_salida, hold_max):
    common_idx, spread, media, desv, z = _spread_zscore(df_a, df_b, n_z)
    z_prev = z.shift(1)

    z_valid = z.notna() & z_prev.notna()

    dejando_de_ampliarse_abajo = z < z_prev
    dejando_de_ampliarse_arriba = z > z_prev

    entradas_largo = z_valid & (z < -umbral_z) & dejando_de_ampliarse_abajo
    entradas_corto = z_valid & (z > umbral_z) & dejando_de_ampliarse_arriba

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    # Aseguramos exclusividad mutua (no deberían solaparse, pero por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    z_abs = z.abs()
    salida_por_z = (z_abs <= umbral_salida).fillna(False)

    # Salida por tiempo máximo en posición: se calcula de forma vectorizada
    # rastreando barras transcurridas desde la última entrada, separadamente
    # para largo y corto, sin usar información futura.
    n = len(common_idx)
    barras_desde_entrada_largo = np.full(n, np.inf)
    barras_desde_entrada_corto = np.full(n, np.inf)

    en_largo = False
    en_corto = False
    contador_largo = 0
    contador_corto = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_z_arr = salida_por_z.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            contador_largo += 1
            if salida_z_arr[i] or contador_largo >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                contador_largo = 0

        if en_corto:
            contador_corto += 1
            if salida_z_arr[i] or contador_corto >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                contador_corto = 0

        if not en_largo and entradas_largo_arr[i]:
            en_largo = True
            contador_largo = 0

        if not en_corto and entradas_corto_arr[i]:
            en_corto = True
            contador_corto = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=common_idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=common_idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto