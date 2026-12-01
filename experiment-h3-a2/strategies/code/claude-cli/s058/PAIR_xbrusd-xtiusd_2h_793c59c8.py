import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "max_bars": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0.0, np.nan)

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    med_vol_a = vol_a.rolling(window=ventana, min_periods=ventana).median()
    med_vol_b = vol_b.rolling(window=ventana, min_periods=ventana).median()
    activo = (vol_a >= med_vol_a) & (vol_b >= med_vol_b)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["med_vol_a"] = med_vol_a
    out["med_vol_b"] = med_vol_b
    out["activo"] = activo
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, max_bars):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, max_bars)
    z = ind["z"]
    activo = ind["activo"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    activo_vals = activo.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        act = activo_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if act and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif act and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -umbral_salida or abs(zi) > umbral_stop or barras_en_pos >= max_bars:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= umbral_salida or abs(zi) > umbral_stop or barras_en_pos >= max_bars:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto