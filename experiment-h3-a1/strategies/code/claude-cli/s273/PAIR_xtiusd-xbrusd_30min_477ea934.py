import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "n_hold": (10, 120, "int"),
    "vol_pctl": (0.80, 0.98, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_stop, n_hold, vol_pctl):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion

    spread_ret = spread.diff()
    vol_realizada = spread_ret.rolling(window=ventana, min_periods=ventana).std()

    ventana_larga = int(ventana * 4)
    vol_umbral = vol_realizada.rolling(
        window=ventana_larga, min_periods=ventana_larga
    ).quantile(vol_pctl)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_realizada"] = vol_realizada
    out["vol_umbral"] = vol_umbral
    out["vol_alta"] = vol_realizada >= vol_umbral

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_stop, n_hold, vol_pctl):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_stop, n_hold, vol_pctl)
    z = ind["z"]
    vol_alta = ind["vol_alta"].fillna(True)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_alta_vals = vol_alta.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_alta_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_z and not vi:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z and not vi:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= 0 or zi < -z_stop or barras_en_posicion >= n_hold:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= 0 or zi > z_stop or barras_en_posicion >= n_hold:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto