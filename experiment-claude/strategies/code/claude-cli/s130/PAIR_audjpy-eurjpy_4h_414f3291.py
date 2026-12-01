import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    # df_a = audjpy, df_b = eurjpy
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    desv_valida = desv.replace(0.0, np.nan)

    zscore = (spread - media) / desv_valida

    banda_sup_entrada = pd.Series(umbral_entrada, index=spread.index)
    banda_inf_entrada = pd.Series(-umbral_entrada, index=spread.index)
    banda_sup_salida = pd.Series(umbral_salida, index=spread.index)
    banda_inf_salida = pd.Series(-umbral_salida, index=spread.index)

    return pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desv,
            "zscore": zscore,
            "banda_sup_entrada": banda_sup_entrada,
            "banda_inf_entrada": banda_inf_entrada,
            "banda_sup_salida": banda_sup_salida,
            "banda_inf_salida": banda_inf_salida,
        },
        index=spread.index,
    )


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_media = abs(zi) < umbral_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (salir_por_media or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (salir_por_media or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto