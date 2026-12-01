import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (50, 400, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.0, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    cociente = close_a / close_b

    media_larga = cociente.rolling(window=ventana, min_periods=ventana).mean()
    desv_larga = cociente.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (cociente - media_larga) / desv_larga.replace(0.0, np.nan)

    banda_inferior = media_larga - umbral_z * desv_larga
    banda_superior = media_larga + umbral_z * desv_larga

    out = pd.DataFrame(index=df_a.index)
    out["cociente"] = cociente
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["z"] = z
    out["banda_inferior"] = banda_inferior
    out["banda_superior"] = banda_superior
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max)
    z = ind["z"]
    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -umbral_salida_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= umbral_salida_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto