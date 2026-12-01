import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "ventana_vol": (10, 80, "int"),
    "barras_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, ventana_vol, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    rango_a = (df_a["high"] - df_a["low"]) / df_a["close"]
    rango_b = (df_b["high"] - df_b["low"]) / df_b["close"]
    rango_medio = (rango_a + rango_b) / 2.0

    rango_roll = rango_medio.rolling(window=ventana_vol, min_periods=ventana_vol).mean()
    mediana_rango = rango_roll.rolling(window=ventana_vol, min_periods=ventana_vol).median()
    vol_elevada = rango_roll > mediana_rango

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["rango_roll"] = rango_roll
    out["mediana_rango"] = mediana_rango
    out["vol_elevada"] = vol_elevada

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, ventana_vol, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, ventana_vol, barras_max)
    z = ind["z"]
    vol_elevada = ind["vol_elevada"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    vol_vals = vol_elevada.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        voli = vol_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if voli and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif voli and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -umbral_salida or barras_en_pos >= barras_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= umbral_salida or barras_en_pos >= barras_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto