import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_stats": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "hold_max": (5, 60, "int"),
}


def _residuo(df_a, df_b, ventana):
    logret_a = np.log(df_a["close"]).diff()
    logret_b = np.log(df_b["close"]).diff()
    acum_a = logret_a.rolling(ventana).sum()
    acum_b = logret_b.rolling(ventana).sum()
    r = acum_a + acum_b
    return r


def indicators(df_a, df_b, ventana, ventana_stats, umbral_z, umbral_salida, hold_max):
    r = _residuo(df_a, df_b, ventana)
    media = r.rolling(ventana_stats).mean()
    desv = r.rolling(ventana_stats).std()
    z = (r - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, ventana_stats, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, ventana_stats, umbral_z, umbral_salida, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if posicion == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zi) < umbral_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if posicion == 1:
                if salir_por_reversion or salir_por_tiempo:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if salir_por_reversion or salir_por_tiempo:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto