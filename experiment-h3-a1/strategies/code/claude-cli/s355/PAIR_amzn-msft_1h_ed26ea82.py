import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (5, 60, "int"),
    "n_z": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.0, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _residual_z(df_a, df_b, n_ret, n_z):
    ret_a = df_a["close"].pct_change(n_ret)
    ret_b = df_b["close"].pct_change(n_ret)
    residual = ret_a - ret_b
    media = residual.rolling(n_z).mean()
    desv = residual.rolling(n_z).std()
    z = (residual - media) / desv.replace(0, np.nan)
    return residual, media, desv, z


def indicators(df_a, df_b, n_ret, n_z, umbral_z_entrada, umbral_z_salida, hold_max):
    residual, media, desv, z = _residual_z(df_a, df_b, n_ret, n_z)
    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = df_a["close"].pct_change(n_ret)
    out["ret_b"] = df_b["close"].pct_change(n_ret)
    out["residual"] = residual
    out["media_residual"] = media
    out["desv_residual"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_ret, n_z, umbral_z_entrada, umbral_z_salida, hold_max):
    _, _, _, z = _residual_z(df_a, df_b, n_ret, n_z)
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    valido = ~np.isnan(z_vals)

    estado = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valido[i]:
            continue
        zi = z_vals[i]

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
            if zi > -umbral_z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto