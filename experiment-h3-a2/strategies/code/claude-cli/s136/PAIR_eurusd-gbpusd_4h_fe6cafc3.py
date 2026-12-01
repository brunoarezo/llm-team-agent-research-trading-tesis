import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "percentil_disp": (30, 80, "int"),
    "hold_max": (10, 120, "int"),
}


def _log_ratio(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, percentil_disp, hold_max):
    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv

    # Amplitud mínima: la desviación actual debe superar un percentil de su
    # propio historial (ventana larga), usando solo datos pasados en cada barra.
    ventana_larga = max(ventana * 3, 60)
    min_disp = desv.rolling(window=ventana_larga, min_periods=ventana_larga).quantile(
        percentil_disp / 100.0
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["min_disp"] = min_disp
    out["amplitud_ok"] = desv > min_disp

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, percentil_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, percentil_disp, hold_max)

    z = ind["z"]
    amplitud_ok = ind["amplitud_ok"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    amp_vals = amplitud_ok.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ai = amp_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if ai and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ai and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto