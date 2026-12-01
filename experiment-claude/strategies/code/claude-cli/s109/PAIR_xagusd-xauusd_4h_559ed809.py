import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (5, 40, "int"),
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _compute_z(df_a, df_b, k, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a_k = log_a - log_a.shift(k)
    ret_b_k = log_b - log_b.shift(k)

    d = (ret_a_k - ret_b_k).reindex(df_a.index)

    media = d.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = d.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (d - media) / desviacion.replace(0.0, np.nan)

    return d, media, desviacion, z


def indicators(df_a, df_b, k, ventana, z_in, hold_max):
    d, media, desviacion, z = _compute_z(df_a, df_b, k, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a_k"] = np.log(df_a["close"]) - np.log(df_a["close"]).shift(k)
    out["ret_b_k"] = np.log(df_b["close"]) - np.log(df_b["close"]).shift(k)
    out["spread_d"] = d
    out["media_d"] = media
    out["desviacion_d"] = desviacion
    out["z"] = z

    return out


def generate_signals(df_a, df_b, k, ventana, z_in, hold_max):
    _, _, _, z = _compute_z(df_a, df_b, k, ventana)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_in:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_in:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruce_cero = (posicion == 1 and zi >= 0.0) or (posicion == -1 and zi <= 0.0)
            tiempo_agotado = barras_en_pos >= hold_max

            if cruce_cero or tiempo_agotado:
                if posicion == 1:
                    salidas_largo.iat[i] = True
                else:
                    salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto