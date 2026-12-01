import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "umbral_vol": (0.5, 1.5, "float"),
    "hold_max": (12, 240, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, umbral_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media) / desv

    vol_b = df_b["volume"]
    vol_media = vol_b.rolling(200, min_periods=200).mean()
    umbral_actividad = vol_media * umbral_vol
    # baja actividad materializada en la barra ya cerrada -> se usa el shift(1)
    vol_b_prev = vol_b.shift(1)
    umbral_actividad_prev = umbral_actividad.shift(1)
    baja_actividad = vol_b_prev < umbral_actividad_prev

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_b_prev"] = vol_b_prev
    out["umbral_actividad_prev"] = umbral_actividad_prev
    out["baja_actividad"] = baja_actividad

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, umbral_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, umbral_vol, hold_max)
    z = ind["z"]
    baja_actividad = ind["baja_actividad"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna()

    cond_entrada_largo = z_valid & baja_actividad.fillna(False) & (z < -z_entrada)
    # simetria: spread caro (z alto) + baja actividad -> corto el spread
    cond_entrada_corto = z_valid & baja_actividad.fillna(False) & (z > z_entrada)

    en_posicion = 0  # 0 = flat, 1 = largo, -1 = corto
    barras_en_posicion = 0

    z_vals = z.values
    entrada_largo_cond = cond_entrada_largo.values
    entrada_corto_cond = cond_entrada_corto.values

    for i in range(n):
        if en_posicion == 0:
            if entrada_largo_cond[i]:
                entradas_largo.iloc[i] = True
                en_posicion = 1
                barras_en_posicion = 0
            elif entrada_corto_cond[i]:
                entradas_corto.iloc[i] = True
                en_posicion = -1
                barras_en_posicion = 0
        elif en_posicion == 1:
            barras_en_posicion += 1
            zi = z_vals[i]
            convergio = (not np.isnan(zi)) and (zi >= -z_salida)
            venc_hold = barras_en_posicion >= hold_max
            if convergio or venc_hold:
                salidas_largo.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0
        elif en_posicion == -1:
            barras_en_posicion += 1
            zi = z_vals[i]
            convergio = (not np.isnan(zi)) and (zi <= z_salida)
            venc_hold = barras_en_posicion >= hold_max
            if convergio or venc_hold:
                salidas_corto.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto