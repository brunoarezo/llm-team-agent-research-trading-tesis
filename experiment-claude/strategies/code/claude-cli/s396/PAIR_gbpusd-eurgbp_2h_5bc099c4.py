import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (50, 500, "int"),
    "umbral_z": (1.0, 4.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _residual(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a + log_b
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv
    return r, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max):
    r, media, desv, z = _residual(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["banda_superior"] = media + umbral_z * desv
    out["banda_inferior"] = media - umbral_z * desv
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max):
    r, media, desv, z = _residual(df_a, df_b, ventana)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    valido = ~np.isnan(z_vals)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valido[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi <= -umbral_z:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= umbral_z:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if posicion == 1 and zi >= -z_salida:
                salir = True
            elif posicion == -1 and zi <= z_salida:
                salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iat[i] = True
                else:
                    salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto