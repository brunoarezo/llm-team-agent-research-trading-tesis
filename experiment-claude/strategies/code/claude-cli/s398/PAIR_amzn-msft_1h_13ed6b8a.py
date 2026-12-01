import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (10, 150, "int"),
    "z_entrada": (0.5, 3.0, "float"),
    "z_salida": (0.0, 0.75, "float"),
    "hold_max": (5, 40, "int"),
    "min_vol": (0.3, 1.2, "float"),
}


def _calc_spread_stats(df_a, df_b, ventana_z):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_index, "close"]
    close_b = df_b.loc[common_index, "close"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    std = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std()

    z_score = (log_ratio - mean) / std.replace(0.0, np.nan)

    long_term_median_std = std.rolling(window=ventana_z, min_periods=ventana_z).median()

    return log_ratio, mean, std, z_score, long_term_median_std, common_index


def indicators(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max, min_vol):
    log_ratio, mean, std, z_score, long_term_median_std, common_index = _calc_spread_stats(
        df_a, df_b, ventana_z
    )

    out = pd.DataFrame(index=common_index)
    out["log_ratio"] = log_ratio
    out["media_rodante"] = mean
    out["desv_rodante"] = std
    out["z_score"] = z_score
    out["mediana_desv_largo"] = long_term_median_std
    out["umbral_vol_minimo"] = min_vol * long_term_median_std

    return out


def generate_signals(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max, min_vol):
    log_ratio, mean, std, z_score, long_term_median_std, common_index = _calc_spread_stats(
        df_a, df_b, ventana_z
    )

    vol_suficiente = std >= (min_vol * long_term_median_std)

    entradas_largo = (z_score < -z_entrada) & vol_suficiente
    entradas_corto = (z_score > z_entrada) & vol_suficiente

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    # Garantiza exclusividad estricta entre entradas largo/corto
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    n = len(common_index)
    salidas_largo = pd.Series(False, index=common_index)
    salidas_corto = pd.Series(False, index=common_index)

    z_vals = z_score.to_numpy()
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0: sin posicion, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            z_valido = not math.isnan(z) if z is not None else False
            cruce_cero = z_valido and (z >= -z_salida)
            tiempo_agotado = barras_en_pos >= hold_max
            if cruce_cero or tiempo_agotado:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            z_valido = not math.isnan(z) if z is not None else False
            cruce_cero = z_valido and (z <= z_salida)
            tiempo_agotado = barras_en_pos >= hold_max
            if cruce_cero or tiempo_agotado:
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

    salidas_largo = pd.Series(salidas_largo_arr, index=common_index)
    salidas_corto = pd.Series(salidas_corto_arr, index=common_index)

    # No permitir entrada y salida simultaneas del mismo lado en la misma barra
    entradas_largo = entradas_largo & ~salidas_largo
    entradas_corto = entradas_corto & ~salidas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto