import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b

    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = ratio.rolling(window=ventana, min_periods=ventana).std()

    ventana_formada = desviacion.notna() & (desviacion > 0)

    z = pd.Series(np.nan, index=ratio.index)
    z[ventana_formada] = (ratio[ventana_formada] - media[ventana_formada]) / desviacion[ventana_formada]

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["ventana_formada"] = ventana_formada

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)

    z = ind["z"]
    valido = ind["ventana_formada"]

    # Se usa solo información cerrada de la barra anterior: desplazamos el z-score
    # y la validez un periodo hacia adelante para decidir con datos ya conocidos.
    z_prev = z.shift(1)
    valido_prev = valido.shift(1).fillna(False).astype(bool)

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_posicion = 0

    z_prev_vals = z_prev.values
    valido_prev_vals = valido_prev.values

    for i in range(len(idx)):
        zc = z_prev_vals[i]
        es_valido = valido_prev_vals[i] and not math.isnan(zc) if not pd.isna(zc) else False

        if en_largo or en_corto:
            barras_en_posicion += 1

        if en_largo:
            salir = (es_valido and abs(zc) < umbral_salida) or (barras_en_posicion >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_posicion = 0
        elif en_corto:
            salir = (es_valido and abs(zc) < umbral_salida) or (barras_en_posicion >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_posicion = 0
        else:
            if es_valido:
                if zc < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    en_largo = True
                    barras_en_posicion = 0
                elif zc > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    en_corto = True
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto