import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_ret": (8, 40, "int"),
    "ventana_z": (40, 250, "int"),
    "umbral_entrada": (1.2, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "barras_max": (10, 60, "int"),
}


def _construir_spread(df_a, df_b, ventana_ret):
    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    ret_acum_a = log_close_a - log_close_a.shift(ventana_ret)
    ret_acum_b = log_close_b - log_close_b.shift(ventana_ret)

    spread = ret_acum_a - ret_acum_b
    return spread


def indicators(df_a, df_b, ventana_ret, ventana_z, umbral_entrada, umbral_salida, barras_max):
    spread = _construir_spread(df_a, df_b, ventana_ret)

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = spread.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z_score"] = z
    return out


def generate_signals(df_a, df_b, ventana_ret, ventana_z, umbral_entrada, umbral_salida, barras_max):
    ind = indicators(df_a, df_b, ventana_ret, ventana_z, umbral_entrada, umbral_salida, barras_max)
    z = ind["z_score"]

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

        if posicion == 1:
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

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto