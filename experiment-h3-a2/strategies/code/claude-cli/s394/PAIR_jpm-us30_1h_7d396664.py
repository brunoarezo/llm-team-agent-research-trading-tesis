import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_beta": (20, 200, "int"),
    "ventana_z": (30, 300, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _residuo(df_a, df_b, ventana_beta):
    x = np.log(df_a["close"])
    y = np.log(df_b["close"])

    dx = x - x.shift(ventana_beta)
    dy = y - y.shift(ventana_beta)

    rx = x.diff()
    ry = y.diff()

    cov = ry.rolling(ventana_beta).cov(rx)
    var = rx.rolling(ventana_beta).var()
    beta = (cov / var).shift(1)

    residuo = dy - beta * dx
    return residuo


def indicators(df_a, df_b, ventana_beta, ventana_z, umbral_z, umbral_salida, hold_max):
    residuo = _residuo(df_a, df_b, ventana_beta)

    media = residuo.rolling(ventana_z).mean()
    desv = residuo.rolling(ventana_z).std()
    z = (residuo - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = residuo
    out["media_residuo"] = media
    out["desv_residuo"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_beta, ventana_z, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_beta, ventana_z, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 flat, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.values
    z_prev_vals = z_prev.values

    for i in range(n):
        zp = z_prev_vals[i]
        zc = z_vals[i]

        if posicion == 0:
            if not np.isnan(zp):
                if zp < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zp > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if (not np.isnan(zc) and zc >= -umbral_salida) or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (not np.isnan(zc) and zc <= umbral_salida) or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto