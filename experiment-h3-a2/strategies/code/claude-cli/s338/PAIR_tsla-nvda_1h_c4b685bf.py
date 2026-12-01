import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_acum": (5, 60, "int"),
    "n_sigma": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _estandarizado(df, n_acum, n_sigma):
    ret = np.log(df["close"]).diff()
    ret_acum = ret.rolling(n_acum).sum()
    sigma = ret.rolling(n_sigma).std()
    return ret_acum / sigma


def indicators(df_a, df_b, n_acum, n_sigma, z_entrada, z_salida, hold_max):
    est_a = _estandarizado(df_a, n_acum, n_sigma)
    est_b = _estandarizado(df_b, n_acum, n_sigma)

    spread = est_a - est_b
    media = spread.rolling(n_sigma).mean()
    sigma_spread = spread.rolling(n_sigma).std()
    z = (spread - media) / sigma_spread

    out = pd.DataFrame(index=df_a.index)
    out["est_a"] = est_a
    out["est_b"] = est_b
    out["spread"] = spread
    out["media_spread"] = media
    out["sigma_spread"] = sigma_spread
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_acum, n_sigma, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_acum, n_sigma, z_entrada, z_salida, hold_max)
    z = ind["z"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        valido = not math.isnan(zi) if not pd.isna(zi) else False

        if posicion == 0:
            if valido:
                if zi < -z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if valido:
                if posicion == 1 and zi >= -z_salida:
                    salir = True
                elif posicion == -1 and zi <= z_salida:
                    salir = True
            if not salir and barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto