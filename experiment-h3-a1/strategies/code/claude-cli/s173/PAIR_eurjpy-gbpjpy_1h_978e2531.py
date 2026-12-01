import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (6, 14, "int"),
}


def _en_ventana_asia(idx):
    horas = idx.hour
    return (horas >= 22) | (horas < 7)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0).shift(1)
    spread_prev = spread.shift(1)

    z = (spread_prev - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    en_ventana = pd.Series(_en_ventana_asia(idx), index=idx)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_ventana_horaria"] = en_ventana

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    idx = ind.index

    z = ind["z"]
    en_ventana = ind["en_ventana_horaria"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valido = z.notna()

    cond_barato = z_valido & en_ventana & (z <= -umbral_entrada)
    cond_caro = z_valido & en_ventana & (z >= umbral_entrada)
    cond_exit_z = z_valido & (z.abs() <= umbral_salida)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_arr = z.to_numpy()
    cond_barato_arr = cond_barato.to_numpy()
    cond_caro_arr = cond_caro.to_numpy()
    cond_exit_arr = cond_exit_z.to_numpy()

    entradas_largo_arr = np.zeros(len(idx), dtype=bool)
    salidas_largo_arr = np.zeros(len(idx), dtype=bool)
    entradas_corto_arr = np.zeros(len(idx), dtype=bool)
    salidas_corto_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if posicion == 0:
            if cond_barato_arr[i]:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif cond_caro_arr[i]:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        else:
            barras_en_pos += 1
            salir_por_reversion = cond_exit_arr[i]
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto