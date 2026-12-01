import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "vol_n": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 90, "int"),
}


def indicators(df_a, df_b, lookback, vol_n, z_in, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(lookback).mean()
    desv = s.rolling(lookback).std()
    z = (s - media) / desv

    vol_actual = s.rolling(vol_n).std()
    vol_mediana = vol_actual.rolling(250).median()

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_actual"] = vol_actual
    out["vol_mediana"] = vol_mediana
    out["filtro_vol"] = vol_actual > vol_mediana
    return out


def generate_signals(df_a, df_b, lookback, vol_n, z_in, z_stop, hold_max):
    ind = indicators(df_a, df_b, lookback, vol_n, z_in, z_stop, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)
    filtro = ind["filtro_vol"]

    idx = df_a.index
    n = len(idx)

    cruce_baja_abajo = (z < -z_in) & (z_prev >= -z_in)
    cruce_sube_arriba = (z > z_in) & (z_prev <= z_in)

    entradas_largo_raw = cruce_baja_abajo & filtro
    entradas_corto_raw = cruce_sube_arriba & filtro

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    en_largo_raw = entradas_largo_raw.values
    en_corto_raw = entradas_corto_raw.values

    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        z_i = z_vals[i]

        if posicion == 0:
            if en_largo_raw[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif en_corto_raw[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = (z_i >= 0.0) or (barras_en_pos >= hold_max) or (abs(z_i) > z_stop)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (z_i <= 0.0) or (barras_en_pos >= hold_max) or (abs(z_i) > z_stop)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto