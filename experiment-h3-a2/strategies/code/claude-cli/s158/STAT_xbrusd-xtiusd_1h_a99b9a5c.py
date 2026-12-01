import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "vol_max": (1.5, 5.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, vol_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(ventana).mean().shift(1)
    desv = spread.rolling(ventana).std().shift(1)
    spread_prev = spread.shift(1)

    z = (spread_prev - media) / desv

    vol_corta = spread.rolling(max(int(ventana // 4), 2)).std().shift(1)
    vol_mediana = vol_corta.expanding(min_periods=ventana).median().shift(1)
    ratio_vol = vol_corta / vol_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_corta"] = vol_corta
    out["vol_mediana"] = vol_mediana
    out["ratio_vol"] = ratio_vol
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, vol_max, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, vol_max, hold_max)
    z = ind["z"]
    ratio_vol = ind["ratio_vol"]

    idx = df_a.index
    n = len(idx)

    filtro_regimen = (ratio_vol <= vol_max).fillna(False)

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    filtro_vals = filtro_regimen.values

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if filtro_vals[i] and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif filtro_vals[i] and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto