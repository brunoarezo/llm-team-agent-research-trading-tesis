import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _residuo_z(df_a, df_b, n_media):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    residuo = log_a - log_b
    media = residuo.rolling(window=n_media, min_periods=n_media).mean()
    desv = residuo.rolling(window=n_media, min_periods=n_media).std(ddof=0)
    z = (residuo - media) / desv
    return residuo, media, desv, z


def indicators(df_a, df_b, n_media, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    residuo, media, desv, z = _residuo_z(df_a, df_b, n_media)
    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = residuo
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_media, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    _, _, _, z = _residuo_z(df_a, df_b, n_media)
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo.iloc[i] = True
            elif zi > umbral_entrada:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto.iloc[i] = True
        else:
            barras_en_posicion += 1
            salir = (
                abs(zi) < umbral_salida
                or abs(zi) > umbral_stop
                or barras_en_posicion >= hold_max
            )
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto