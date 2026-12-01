import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_n": (5, 40, "int"),
    "vol_n": (10, 80, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _zscore_spread(df_a, df_b, ret_n, vol_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a.pct_change(ret_n)
    ret_b = close_b.pct_change(ret_n)

    bar_ret_a = close_a.pct_change()
    bar_ret_b = close_b.pct_change()

    vol_a = bar_ret_a.rolling(vol_n).std()
    vol_b = bar_ret_b.rolling(vol_n).std()

    norm_a = ret_a / vol_a
    norm_b = ret_b / vol_b

    spread = norm_a - norm_b

    media = spread.rolling(vol_n).mean()
    desviacion = spread.rolling(vol_n).std()

    z = (spread - media) / desviacion

    return spread, media, desviacion, z


def indicators(df_a, df_b, ret_n, vol_n, z_entrada, hold_max):
    spread, media, desviacion, z = _zscore_spread(df_a, df_b, ret_n, vol_n)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = df_a["close"].pct_change(ret_n)
    out["ret_b"] = df_b["close"].pct_change(ret_n)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = z
    out["umbral_largo"] = -z_entrada
    out["umbral_corto"] = z_entrada

    return out


def generate_signals(df_a, df_b, ret_n, vol_n, z_entrada, hold_max):
    _, _, _, z = _zscore_spread(df_a, df_b, ret_n, vol_n)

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
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi > 0 or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi < 0 or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto