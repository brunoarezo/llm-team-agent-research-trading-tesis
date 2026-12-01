import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (30, 250, "int"),
    "umbral_z": (1.0, 3.5, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    disp_mediana = desv.rolling(ventana, min_periods=ventana).median()
    return spread, media, desv, z, disp_mediana


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    spread, media, desv, z, disp_mediana = _spread_zscore(df_a, df_b, ventana)
    dispersion_alta = desv > disp_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    out["disp_mediana"] = disp_mediana
    out["dispersion_alta"] = dispersion_alta
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["zscore"]
    dispersion_alta = ind["dispersion_alta"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    disp_vals = dispersion_alta.values
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        di = disp_vals[i]

        if posicion == 0:
            if di and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif di and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto