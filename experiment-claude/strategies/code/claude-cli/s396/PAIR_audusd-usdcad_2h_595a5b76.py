import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_mediana": (60, 500, "int"),
    "umbral_desv": (1.5, 3.5, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (6, 60, "int"),
}


def indicators(df_a, df_b, ventana_mediana, umbral_desv, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    mediana = log_spread.rolling(ventana_mediana, min_periods=ventana_mediana).median()
    abs_dev = (log_spread - mediana).abs()
    mad = abs_dev.rolling(ventana_mediana, min_periods=ventana_mediana).median()

    z = (log_spread - mediana) / mad.replace(0.0, np.nan)

    out = pd.DataFrame(index=log_spread.index)
    out["log_spread"] = log_spread
    out["mediana"] = mediana
    out["mad"] = mad
    out["z"] = z
    out["umbral_entrada_inf"] = -umbral_desv
    out["umbral_entrada_sup"] = umbral_desv
    out["umbral_salida_inf"] = -umbral_salida
    out["umbral_salida_sup"] = umbral_salida

    return out


def generate_signals(df_a, df_b, ventana_mediana, umbral_desv, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_mediana, umbral_desv, umbral_salida, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zv <= -umbral_desv:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zv >= umbral_desv:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zv >= -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zv <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto