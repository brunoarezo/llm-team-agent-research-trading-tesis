import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "n_vol": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, n_media, n_vol, z_in, z_out, hold_max):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(n_media).mean()
    sigma = ratio.rolling(n_media).std()
    z = (ratio - media) / sigma

    ret_a = df_a["close"].pct_change()
    vol_a = ret_a.rolling(n_vol).std()
    vol_media = vol_a.rolling(n_media).mean()

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_media"] = vol_media
    out["dislocacion"] = vol_a > vol_media
    return out


def generate_signals(df_a, df_b, n_media, n_vol, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, n_media, n_vol, z_in, z_out, hold_max)
    z = ind["z"]
    dislocacion = ind["dislocacion"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    disl_vals = dislocacion.values

    for i in range(n):
        zi = z_vals[i]
        di = disl_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_in and di:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_in and di:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_out or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_out or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto