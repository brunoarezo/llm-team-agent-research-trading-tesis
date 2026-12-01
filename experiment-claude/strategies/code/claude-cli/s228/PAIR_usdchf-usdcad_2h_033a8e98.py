import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "ventana_vol_ref": (100, 400, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, ventana_vol_ref):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    desv_mediana = desv.rolling(window=ventana_vol_ref, min_periods=ventana_vol_ref).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["desv_suficiente"] = desv > desv_mediana

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, ventana_vol_ref):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, ventana_vol_ref)

    z = ind["z"]
    desv_suficiente = ind["desv_suficiente"].fillna(False)

    index = df_a.index
    n = len(index)

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    z_vals = z.to_numpy()
    cond_vol = desv_suficiente.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vol_ok = cond_vol[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if vol_ok and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vol_ok and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto