import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "p_retorno": (2, 30, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_z_salida_stop": (2.5, 6.0, "float"),
    "barras_max": (5, 80, "int"),
}


def indicators(df_a, df_b, ventana, p_retorno, umbral_z, umbral_z_salida_stop, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a.pct_change(p_retorno)
    ret_b = close_b.pct_change(p_retorno)

    spread = ret_a - ret_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(index=close_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["umbral_z"] = umbral_z
    out["umbral_z_salida_stop"] = umbral_z_salida_stop
    return out


def generate_signals(df_a, df_b, ventana, p_retorno, umbral_z, umbral_z_salida_stop, barras_max):
    ind = indicators(df_a, df_b, ventana, p_retorno, umbral_z, umbral_z_salida_stop, barras_max)
    z = ind["z"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if posicion == 1:
                salidas_largo.iloc[i] = True
            elif posicion == -1:
                salidas_corto.iloc[i] = True
            posicion = 0
            barras_en_posicion = 0
            continue

        if posicion == 0:
            if zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi >= umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            cruce_cero = zi >= 0.0
            stop = zi <= -umbral_z_salida_stop
            tiempo_agotado = barras_en_posicion >= barras_max

            if cruce_cero or stop or tiempo_agotado:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            cruce_cero = zi <= 0.0
            stop = zi >= umbral_z_salida_stop
            tiempo_agotado = barras_en_posicion >= barras_max

            if cruce_cero or stop or tiempo_agotado:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto