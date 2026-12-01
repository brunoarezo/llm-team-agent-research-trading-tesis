import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "vol_win": (100, 400, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, vol_win, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sd = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / sd

    sd_mediana = sd.rolling(window=vol_win, min_periods=vol_win).median()
    banda_ampliada = sd > sd_mediana

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["sd"] = sd
    out["zscore"] = zscore
    out["sd_mediana"] = sd_mediana
    out["banda_ampliada"] = banda_ampliada

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_win, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_win, hold_max)

    zscore = ind["zscore"]
    banda_ampliada = ind["banda_ampliada"]

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    valid = zscore.notna() & banda_ampliada.notna()

    cond_barato = valid & (zscore < -umbral_z) & banda_ampliada
    cond_caro = valid & (zscore > umbral_z) & banda_ampliada

    z_vals = zscore.values
    barato_vals = cond_barato.values
    caro_vals = cond_caro.values
    valid_vals = valid.values

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if not valid_vals[i]:
            if posicion != 0:
                barras_en_posicion += 1
            continue

        z = z_vals[i]

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_vals[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            cruzo_cero = (not math.isnan(z)) and (z >= 0.0)
            expiro = barras_en_posicion >= hold_max
            if cruzo_cero or expiro:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            cruzo_cero = (not math.isnan(z)) and (z <= 0.0)
            expiro = barras_en_posicion >= hold_max
            if cruzo_cero or expiro:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=zscore.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=zscore.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=zscore.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=zscore.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto