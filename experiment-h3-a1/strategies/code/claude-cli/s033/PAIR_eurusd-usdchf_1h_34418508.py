import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "entrada_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 1.0, "float"),
    "hold_max": (10, 300, "int"),
    "ventana_atr": (20, 200, "int"),
}


def indicators(df_a, df_b, ventana_z, entrada_z, salida_z, hold_max, ventana_atr):
    # df_a = eurusd, df_b = usdchf
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # residuo sintético eurchf (usdchf está invertido respecto al dólar)
    r = log_a + log_b

    media = r.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = r.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)
    z = (r - media) / desv.replace(0.0, np.nan)

    # true range del residuo sintético, aproximado a partir de las TR de cada pata
    prev_close_a = df_a["close"].shift(1)
    tr_a = pd.concat(
        [
            df_a["high"] - df_a["low"],
            (df_a["high"] - prev_close_a).abs(),
            (df_a["low"] - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)

    prev_close_b = df_b["close"].shift(1)
    tr_b = pd.concat(
        [
            df_b["high"] - df_b["low"],
            (df_b["high"] - prev_close_b).abs(),
            (df_b["low"] - prev_close_b).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # tr relativo (en log-espacio aproximado) de cada pata, sumado como proxy del rango del residuo
    tr_rel_a = tr_a / df_a["close"]
    tr_rel_b = tr_b / df_b["close"]
    tr_residuo = tr_rel_a + tr_rel_b

    atr_residuo = tr_residuo.rolling(window=ventana_atr, min_periods=ventana_atr).mean()
    atr_mediana = atr_residuo.rolling(window=300, min_periods=300).median()

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["atr_residuo"] = atr_residuo
    out["atr_mediana"] = atr_mediana
    out["filtro_volatilidad"] = atr_residuo > atr_mediana

    return out


def generate_signals(df_a, df_b, ventana_z, entrada_z, salida_z, hold_max, ventana_atr):
    ind = indicators(df_a, df_b, ventana_z, entrada_z, salida_z, hold_max, ventana_atr)

    z = ind["z"]
    filtro_vol = ind["filtro_volatilidad"].fillna(False)

    z_valido = z.notna()

    cond_largo_base = z_valido & filtro_vol & (z < -entrada_z)
    cond_corto_base = z_valido & filtro_vol & (z > entrada_z)
    cond_salida_z = z_valido & (z.abs() < salida_z)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    cond_largo_base_arr = cond_largo_base.to_numpy()
    cond_corto_base_arr = cond_corto_base.to_numpy()
    cond_salida_z_arr = cond_salida_z.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 0:
            if cond_largo_base_arr[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_corto_base_arr[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_z = cond_salida_z_arr[i]
            salir_por_tiempo = barras_en_posicion >= hold_max

            if posicion == 1 and (salir_por_z or salir_por_tiempo):
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (salir_por_z or salir_por_tiempo):
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto