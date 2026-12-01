import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = r.rolling(window=ventana, min_periods=ventana).std().shift(1)

    z = (r - media) / desv
    z = z.where(desv > 0)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if not np.isnan(zi):
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False
            if not np.isnan(zi) and abs(zi) < umbral_salida:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto