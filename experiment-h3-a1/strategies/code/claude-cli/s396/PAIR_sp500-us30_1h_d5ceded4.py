import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (4, 40, "int"),
    "filtro_vol_min": (0.4, 1.2, "float"),
}


def _spread_stats(df_a, df_b, ventana_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    residuo = log_a - log_b
    media = residuo.rolling(window=ventana_z, min_periods=ventana_z).mean()
    sigma = residuo.rolling(window=ventana_z, min_periods=ventana_z).std()
    z = (residuo - media) / sigma
    sigma_mediana = sigma.expanding(min_periods=ventana_z).median()
    return residuo, media, sigma, z, sigma_mediana


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max, filtro_vol_min):
    residuo, media, sigma, z, sigma_mediana = _spread_stats(df_a, df_b, ventana_z)
    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = residuo
    out["media"] = media
    out["sigma"] = sigma
    out["sigma_mediana"] = sigma_mediana
    out["z"] = z
    out["filtro_vol_ok"] = sigma >= (sigma_mediana * filtro_vol_min)
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max, filtro_vol_min):
    residuo, media, sigma, z, sigma_mediana = _spread_stats(df_a, df_b, ventana_z)

    filtro_vol_ok = sigma >= (sigma_mediana * filtro_vol_min)
    valido = z.notna() & filtro_vol_ok

    entradas_largo = valido & (z < -umbral_z)
    entradas_corto = valido & (z > umbral_z)

    # Asegurar exclusividad (no debería ocurrir, pero por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_por_z = z.abs() < umbral_salida
    salidas_por_z = salidas_por_z.fillna(False)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    entradas_largo_arr = entradas_largo.values
    entradas_corto_arr = entradas_corto.values
    salida_z_arr = salidas_por_z.values
    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if salida_z_arr[i] or barras_en_pos >= hold_max:
                sal_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salida_z_arr[i] or barras_en_pos >= hold_max:
                sal_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(sal_largo_arr, index=idx)
    salidas_corto = pd.Series(sal_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto