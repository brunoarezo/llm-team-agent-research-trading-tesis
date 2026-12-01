import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "acum_win": (5, 40, "int"),
    "vol_win": (10, 80, "int"),
    "media_z": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (10, 150, "int"),
}


def _componentes(df_a, df_b, acum_win, vol_win, media_z):
    log_ret_a = np.log(df_a["close"]).diff()
    log_ret_b = np.log(df_b["close"]).diff()

    r_a = log_ret_a.rolling(acum_win).sum() / log_ret_a.rolling(vol_win).std()
    r_b = log_ret_b.rolling(acum_win).sum() / log_ret_b.rolling(vol_win).std()

    d = r_a - r_b
    media = d.rolling(media_z).mean()
    desv = d.rolling(media_z).std()
    z = (d - media) / desv

    return r_a, r_b, d, media, desv, z


def indicators(df_a, df_b, acum_win, vol_win, media_z, z_in, hold_max):
    r_a, r_b, d, media, desv, z = _componentes(df_a, df_b, acum_win, vol_win, media_z)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["media_d"] = media
    out["desv_d"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, acum_win, vol_win, media_z, z_in, hold_max):
    _, _, _, _, _, z = _componentes(df_a, df_b, acum_win, vol_win, media_z)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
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
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= 0 or barras_en_pos >= hold_max:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= 0 or barras_en_pos >= hold_max:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto