import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (s - media) / desv
    desv_mediana = desv.rolling(window=500, min_periods=1).median()
    return s, media, desv, z, desv_mediana


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    s, media, desv, z, desv_mediana = _spread_stats(df_a, df_b, ventana)

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = s
    df["media_spread"] = media
    df["desv_spread"] = desv
    df["z"] = z
    df["desv_mediana_500"] = desv_mediana
    df["desv_por_encima_mediana"] = desv > desv_mediana
    return df


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    s, media, desv, z, desv_mediana = _spread_stats(df_a, df_b, ventana)

    n = len(df_a)
    filtro_vol = desv > desv_mediana
    z_valido = z.notna() & filtro_vol

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    valido_vals = z_valido.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido_i = valido_vals[i]

        if posicion == 0:
            if valido_i and zi <= -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido_i and zi >= umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir_por_reversion = (not math.isnan(zi)) and abs(zi) <= umbral_salida
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir_por_reversion = (not math.isnan(zi)) and abs(zi) <= umbral_salida
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto