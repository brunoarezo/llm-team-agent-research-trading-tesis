import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "vol_max": (0.02, 0.25, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, vol_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b

    media = ratio.rolling(ventana).mean().shift(1)
    desv = ratio.rolling(ventana).std().shift(1)

    z = (ratio - media) / desv
    vol_rel = desv / media

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_rel"] = vol_rel

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_max, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_max, hold_max)
    z = ind["z"]
    vol_rel = ind["vol_rel"]

    n = len(df_a)
    index = df_a.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    valido = z.notna() & vol_rel.notna()
    filtro_vol = vol_rel < vol_max

    z_vals = z.values
    valido_vals = valido.values
    filtro_vals = filtro_vol.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]
        filtro_ok = filtro_vals[i]

        if posicion == 0:
            if filtro_ok and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif filtro_ok and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= 0 or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= 0 or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto