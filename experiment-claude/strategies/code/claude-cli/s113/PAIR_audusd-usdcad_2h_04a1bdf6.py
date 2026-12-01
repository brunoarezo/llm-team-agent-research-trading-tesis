import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "media_n": (20, 200, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 150, "int"),
    "vol_mult": (0.8, 2.0, "float"),
}


def indicators(df_a, df_b, media_n, k_entrada, k_salida, hold_max, vol_mult):
    # df_a = audusd, df_b = usdcad
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Comprar aud y vender cad exige SUMAR (usdcad está invertido respecto al aud)
    spread = log_a + log_b

    media = spread.rolling(media_n, min_periods=media_n).mean()
    desv = spread.rolling(media_n, min_periods=media_n).std()

    z = (spread - media) / desv

    # amplitud del residuo: la desviación reciente debe superar su propia mediana histórica
    desv_mediana = desv.rolling(media_n * 3, min_periods=media_n * 3).median()
    amplitud_ok = desv > (desv_mediana * vol_mult)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["amplitud_ok"] = amplitud_ok

    return out


def generate_signals(df_a, df_b, media_n, k_entrada, k_salida, hold_max, vol_mult):
    ind = indicators(df_a, df_b, media_n, k_entrada, k_salida, hold_max, vol_mult)
    z = ind["z"]
    z_prev = z.shift(1)
    amplitud_ok = ind["amplitud_ok"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & z_prev.notna() & amplitud_ok.fillna(False)

    # BARATO: cruce hacia abajo de -k_entrada -> largo el spread (comprar aud, vender cad)
    cruza_abajo = (z < -k_entrada) & (z_prev >= -k_entrada) & valid
    # CARO: cruce hacia arriba de +k_entrada -> corto el spread (vender aud, comprar cad)
    cruza_arriba = (z > k_entrada) & (z_prev <= k_entrada) & valid

    cierre_por_z = (z.abs() < k_salida) & z.notna()

    # Estado de posición simulado barra a barra, respetando hold_max y exclusividad
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    cruza_abajo_v = cruza_abajo.values
    cruza_arriba_v = cruza_arriba.values
    cierre_v = cierre_por_z.values

    for i in range(n):
        if position == 1:
            bars_in_pos += 1
            if cierre_v[i] or bars_in_pos >= hold_max:
                salidas_largo_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if cierre_v[i] or bars_in_pos >= hold_max:
                salidas_corto_arr[i] = True
                position = 0
                bars_in_pos = 0
        else:
            if cruza_abajo_v[i]:
                entradas_largo_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif cruza_arriba_v[i]:
                entradas_corto_arr[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto