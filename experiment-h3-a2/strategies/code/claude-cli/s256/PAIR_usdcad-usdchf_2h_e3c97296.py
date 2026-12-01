import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "pend_max": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def _spread_zscore(df_a, df_b, ma_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ma_n, min_periods=ma_n).mean()
    desv = spread.rolling(window=ma_n, min_periods=ma_n).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    medio_n = max(int(ma_n // 2), 1)
    media_pasada = media.shift(medio_n)
    pendiente = (media - media_pasada) / desv.replace(0.0, np.nan)

    return spread, media, desv, z, pendiente


def indicators(df_a, df_b, ma_n, z_entrada, z_salida, pend_max, hold_max):
    spread, media, desv, z, pendiente = _spread_zscore(df_a, df_b, ma_n)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["pendiente"] = pendiente
    out["ancla_plana"] = pendiente.abs() < pend_max
    return out


def generate_signals(df_a, df_b, ma_n, z_entrada, z_salida, pend_max, hold_max):
    spread, media, desv, z, pendiente = _spread_zscore(df_a, df_b, ma_n)

    ancla_plana = pendiente.abs() < pend_max

    z_valido = z.notna()
    pendiente_valida = pendiente.notna()
    filtro_entrada = ancla_plana & z_valido & pendiente_valida

    barato = filtro_entrada & (z < -z_entrada)
    caro = filtro_entrada & (z > z_entrada)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    barato_vals = barato.to_numpy()
    caro_vals = caro.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if barato_vals[i]:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif caro_vals[i]:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        else:
            barras_en_pos += 1
            z_vuelto = (not np.isnan(zi)) and (abs(zi) < z_salida)
            tiempo_agotado = barras_en_pos >= hold_max

            if posicion == 1 and (z_vuelto or tiempo_agotado):
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (z_vuelto or tiempo_agotado):
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto