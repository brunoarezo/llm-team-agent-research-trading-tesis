import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_stats": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 300, "int"),
}


def _z_score(df_a, df_b, ventana, ventana_stats):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a - log_a.shift(ventana)
    ret_b = log_b - log_b.shift(ventana)

    spread = ret_a - ret_b
    media = spread.rolling(window=ventana_stats, min_periods=ventana_stats).mean()
    desv = spread.rolling(window=ventana_stats, min_periods=ventana_stats).std()

    z = (spread - media) / desv.replace(0, np.nan)

    return spread, media, desv, z


def indicators(df_a, df_b, ventana, ventana_stats, umbral_z_entrada, umbral_z_salida, hold_max):
    spread, media, desv, z = _z_score(df_a, df_b, ventana, ventana_stats)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z_score"] = z
    out["umbral_entrada"] = umbral_z_entrada
    out["umbral_salida"] = umbral_z_salida

    return out


def generate_signals(df_a, df_b, ventana, ventana_stats, umbral_z_entrada, umbral_z_salida, hold_max):
    _, _, _, z = _z_score(df_a, df_b, ventana, ventana_stats)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if estado != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if estado == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    estado = 0
                    barras_en_pos = 0
            continue

        if estado == 0:
            if zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto