import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "vol_n": (5, 60, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_exit, vol_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) + np.log(close_b)
    media_s = s.rolling(window=ventana, min_periods=ventana).mean()
    desv_s = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media_s) / desv_s

    vol_s = s.rolling(window=vol_n, min_periods=vol_n).std()
    vol_mediana = vol_s.rolling(window=ventana, min_periods=ventana).median()
    filtro_vol_ok = vol_s < vol_mediana

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["media_s"] = media_s
    out["desv_s"] = desv_s
    out["z"] = z
    out["vol_s"] = vol_s
    out["vol_mediana"] = vol_mediana
    out["filtro_vol_ok"] = filtro_vol_ok
    out["z_entry_sup"] = umbral_z
    out["z_entry_inf"] = -umbral_z
    out["z_exit_nivel"] = z_exit

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_exit, vol_n, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_exit, vol_n, hold_max)
    z = ind["z"]
    filtro = ind["filtro_vol_ok"]

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0
    barras_en_pos = 0

    for i in range(len(idx)):
        zi = z.iloc[i]
        fi = filtro.iloc[i]

        if pd.isna(zi) or pd.isna(fi):
            continue

        if posicion == 0:
            if bool(fi) and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif bool(fi) and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto