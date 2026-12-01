import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 240, "int"),
    "umbral_entrada": (1.2, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_ruptura": (3.0, 5.5, "float"),
    "barras_max": (20, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_ruptura, barras_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desviacion

    vol_percentil20 = desviacion.rolling(window=ventana, min_periods=ventana).quantile(0.20)
    vol_suficiente = desviacion > vol_percentil20

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["vol_percentil20"] = vol_percentil20
    out["vol_suficiente"] = vol_suficiente
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_ruptura, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_ruptura, barras_max)
    z = ind["zscore"]
    vol_ok = ind["vol_suficiente"]

    valido = z.notna() & vol_ok

    entradas_largo = valido & (z < -umbral_entrada)
    entradas_corto = valido & (z > umbral_entrada)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    z_vals = z.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values

    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)
    entradas_largo_out = np.zeros(n, dtype=bool)
    entradas_corto_out = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        z_valida = not math.isnan(zi) if zi == zi else False
        z_valida = not (zi != zi)  # True si zi no es NaN

        if en_largo:
            barras_en_pos += 1
            salir = False
            if z_valida and abs(zi) < umbral_salida:
                salir = True
            elif z_valida and abs(zi) > umbral_ruptura:
                salir = True
            elif barras_en_pos >= barras_max:
                salir = True
            if salir:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = False
            if z_valida and abs(zi) < umbral_salida:
                salir = True
            elif z_valida and abs(zi) > umbral_ruptura:
                salir = True
            elif barras_en_pos >= barras_max:
                salir = True
            if salir:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                entradas_largo_out[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                entradas_corto_out[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(entradas_largo_out, index=idx)
    salidas_largo_final = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto_final = pd.Series(entradas_corto_out, index=idx)
    salidas_corto_final = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final