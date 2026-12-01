import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "umbral_z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _log_spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    return spread, media, desv


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max):
    spread, media, desv = _log_spread_stats(df_a, df_b, ventana)
    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z_score"] = z
    out["vol_media"] = desv.rolling(window=ventana, min_periods=ventana).mean()
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max)
    z = ind["z_score"]
    desv = ind["desv_spread"]
    vol_min = ind["vol_media"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    desv_vals = desv.values
    vol_min_vals = vol_min.values

    for i in range(n):
        zi = z_vals[i]
        di = desv_vals[i]
        vmin_i = vol_min_vals[i]

        if np.isnan(zi) or np.isnan(di) or np.isnan(vmin_i):
            continue

        vol_suficiente = di > vmin_i

        if en_posicion == 0:
            if vol_suficiente and zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                en_posicion = 1
                barras_en_posicion = 0
            elif vol_suficiente and zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                en_posicion = -1
                barras_en_posicion = 0
        elif en_posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_z_salida:
                salidas_largo.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0
            elif zi < -umbral_z_stop:
                salidas_largo.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0
            elif barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0
        elif en_posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_z_salida:
                salidas_corto.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0
            elif zi > umbral_z_stop:
                salidas_corto.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0
            elif barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto