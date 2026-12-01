import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 400, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (6, 60, "int"),
}


def _compute_z(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return r, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    r, media, desv, z = _compute_z(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread_log"] = r
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z_score"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    _, _, _, z = _compute_z(df_a, df_b, ventana)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if not np.isnan(zi):
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = (not np.isnan(zi)) and (abs(zi) < umbral_salida)
            salir_por_tiempo = barras_en_pos >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto