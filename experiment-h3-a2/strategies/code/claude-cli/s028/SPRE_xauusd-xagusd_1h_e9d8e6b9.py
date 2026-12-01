import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    residuo = np.log(close_a) - np.log(close_b)
    media = residuo.rolling(window=ventana, min_periods=ventana).mean()
    desv = residuo.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (residuo - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = residuo
    out["media_movil"] = media
    out["desv_tipica"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    cruce_abajo = (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruce_arriba = (z > umbral_entrada) & (z_prev <= umbral_entrada)

    entradas_largo = cruce_abajo.fillna(False).to_numpy(copy=True)
    entradas_corto = cruce_arriba.fillna(False).to_numpy(copy=True)

    z_vals = z.to_numpy(copy=True)
    n = len(z_vals)

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        z_valido = not np.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            salir = False
            if z_valido and (abs(zi) < umbral_salida or abs(zi) > umbral_stop):
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo[i] = True
                en_largo = False
                barras_en_pos = 0

        elif en_corto:
            barras_en_pos += 1
            salir = False
            if z_valido and (abs(zi) < umbral_salida or abs(zi) > umbral_stop):
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto[i]:
                en_corto = True
                barras_en_pos = 0

    entradas_largo_s = pd.Series(entradas_largo, index=df_a.index)
    entradas_corto_s = pd.Series(entradas_corto, index=df_a.index)
    salidas_largo_s = pd.Series(salidas_largo, index=df_a.index)
    salidas_corto_s = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s