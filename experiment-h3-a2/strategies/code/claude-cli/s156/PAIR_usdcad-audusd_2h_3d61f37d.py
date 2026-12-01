import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _log_spread(df_a, df_b):
    # df_a = usdcad, df_b = audusd
    # s_t = log(1/close_usdcad) - log(close_audusd)
    return -np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    s = _log_spread(a, b)

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desv

    desv_mediana = desv.rolling(window=200, min_periods=200).median()
    filtro_vol = desv > desv_mediana

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media_movil"] = media
    out["desviacion"] = desv
    out["z_score"] = z
    out["desv_mediana_200"] = desv_mediana
    out["filtro_volatilidad"] = filtro_vol

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max)

    z = ind["z_score"]
    z_prev = z.shift(1)
    filtro_vol_prev = ind["filtro_volatilidad"].shift(1)

    n = len(ind)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    posicion = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z_prev.values
    filtro_vals = filtro_vol_prev.values

    for i in range(n):
        zc = z_vals[i]
        fv = filtro_vals[i]

        if pd.isna(zc) or pd.isna(fv):
            continue

        if posicion == 0:
            if fv and zc < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fv and zc > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zc) < umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zc) < umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto