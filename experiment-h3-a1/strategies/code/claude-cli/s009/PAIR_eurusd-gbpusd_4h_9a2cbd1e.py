import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (15, 60, "int"),
    "umbral_entrada": (1.2, 3.0, "float"),
    "umbral_salida": (0.2, 1.2, "float"),
    "barras_max": (10, 60, "int"),
}


def _log_ret_acumulado(df, ventana):
    log_close = np.log(df["close"])
    return log_close - log_close.shift(ventana)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max):
    ret_a = _log_ret_acumulado(df_a, ventana)
    ret_b = _log_ret_acumulado(df_b, ventana)

    spread = ret_a - ret_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max)
    z = ind["zscore"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi <= -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi >= umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -umbral_salida or barras_en_posicion >= barras_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= umbral_salida or barras_en_posicion >= barras_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto