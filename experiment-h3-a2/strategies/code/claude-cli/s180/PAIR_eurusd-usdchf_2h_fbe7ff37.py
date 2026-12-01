import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "min_dev_mult": (0.5, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, min_dev_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # s = log(eurusd) + log(usdchf) equivale a log(eurchf)
    s = log_a + log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (s - media) / desv

    # desviacion absoluta de s respecto a su media
    desviacion_abs = (s - media).abs()

    # desviacion tipica de los retornos de s (barra a barra), usando la misma ventana
    ret_s = s.diff()
    desv_ret = ret_s.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    umbral_min_dev = min_dev_mult * desv_ret

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["s"] = s
    out["media_s"] = media
    out["desv_s"] = desv
    out["zscore"] = zscore
    out["desviacion_abs"] = desviacion_abs
    out["desv_ret_s"] = desv_ret
    out["umbral_min_dev"] = umbral_min_dev

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, min_dev_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, min_dev_mult, hold_max)

    z = ind["zscore"]
    desviacion_abs = ind["desviacion_abs"]
    umbral_min_dev = ind["umbral_min_dev"]

    valido = z.notna() & desviacion_abs.notna() & umbral_min_dev.notna()
    condicion_magnitud = desviacion_abs > umbral_min_dev

    barato = valido & condicion_magnitud & (z < -umbral_z)
    caro = valido & condicion_magnitud & (z > umbral_z)

    cerca_cero = valido & (z.abs() < umbral_salida)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    barato_arr = barato.to_numpy()
    caro_arr = caro.to_numpy()
    salida_arr = cerca_cero.to_numpy()

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    ent_largo = np.zeros(n, dtype=bool)
    sal_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if barato_arr[i]:
                posicion = 1
                barras_en_pos = 0
                ent_largo[i] = True
            elif caro_arr[i]:
                posicion = -1
                barras_en_pos = 0
                ent_corto[i] = True
        else:
            barras_en_pos += 1
            forzar_salida = barras_en_pos >= hold_max
            if posicion == 1:
                if salida_arr[i] or forzar_salida:
                    sal_largo[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if salida_arr[i] or forzar_salida:
                    sal_corto[i] = True
                    posicion = 0
                    barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    entradas_corto = pd.Series(ent_corto, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto