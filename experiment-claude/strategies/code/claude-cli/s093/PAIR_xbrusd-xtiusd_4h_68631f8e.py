import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    spread = df_a["close"] - df_b["close"]
    ret_a = df_a["close"].pct_change()
    vol_norm = ret_a.rolling(window=ventana, min_periods=ventana).std()

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = vol_norm.replace(0.0, np.nan)

    z = (spread - media) / desviacion
    return spread, media, desviacion, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    spread, media, desviacion, z = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desviacion_vol"] = desviacion
    out["zscore"] = z
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    spread, media, desviacion, z = _spread_zscore(df_a, df_b, ventana)

    z_valid = z.notna()

    largo_raw = z_valid & (z < -umbral_entrada)
    corto_raw = z_valid & (z > umbral_entrada)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_arr = z.to_numpy()
    largo_raw_arr = largo_raw.to_numpy()
    corto_raw_arr = corto_raw.to_numpy()

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_arr[i]
        zi_valido = not math.isnan(zi) if not pd.isna(zi) else False
        zi_valido = z_valid.iat[i]

        if en_posicion == 0:
            if largo_raw_arr[i]:
                entradas_largo.iat[i] = True
                en_posicion = 1
                barras_en_posicion = 0
            elif corto_raw_arr[i]:
                entradas_corto.iat[i] = True
                en_posicion = -1
                barras_en_posicion = 0
        elif en_posicion == 1:
            barras_en_posicion += 1
            salir_por_reversion = zi_valido and (zi > -umbral_salida)
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_largo.iat[i] = True
                en_posicion = 0
                barras_en_posicion = 0
        elif en_posicion == -1:
            barras_en_posicion += 1
            salir_por_reversion = zi_valido and (zi < umbral_salida)
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_corto.iat[i] = True
                en_posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto