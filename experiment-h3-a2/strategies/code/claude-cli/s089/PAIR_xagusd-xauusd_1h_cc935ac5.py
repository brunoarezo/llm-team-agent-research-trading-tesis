import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (4, 24, "int"),
    "n_media": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (4, 48, "int"),
}


def _spread(df_a, df_b, k, n_media):
    # df_a = xauusd (oro), df_b = xagusd (plata)
    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    r_oro = log_close_a - log_close_a.shift(k)
    r_plata = log_close_b - log_close_b.shift(k)

    d = r_plata - r_oro

    media = d.rolling(window=n_media, min_periods=n_media).mean()
    desv = d.rolling(window=n_media, min_periods=n_media).std()

    z = (d - media) / desv.replace(0, np.nan)

    return d, media, desv, z


def indicators(df_a, df_b, k, n_media, umbral_z, hold_max):
    d, media, desv, z = _spread(df_a, df_b, k, n_media)

    out = pd.DataFrame(index=df_a.index)
    out["r_oro"] = np.log(df_a["close"]) - np.log(df_a["close"]).shift(k)
    out["r_plata"] = np.log(df_b["close"]) - np.log(df_b["close"]).shift(k)
    out["d"] = d
    out["media_d"] = media
    out["desv_d"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, k, n_media, umbral_z, hold_max):
    d, media, desv, z = _spread(df_a, df_b, k, n_media)

    valido = z.notna()

    cond_largo = valido & (z < -umbral_z)
    cond_corto = valido & (z > umbral_z)
    cond_cierre = valido & (z >= 0)
    cond_cierre_corto = valido & (z <= 0)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= 0 or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= 0 or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto