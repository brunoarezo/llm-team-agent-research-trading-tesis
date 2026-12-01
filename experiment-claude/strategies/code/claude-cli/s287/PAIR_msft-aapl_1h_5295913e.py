import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "confirmacion": (0.2, 0.8, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, confirmacion, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / sigma

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, confirmacion, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, confirmacion, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    nivel_confirmacion = umbral_entrada * confirmacion

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    z_prev_vals = z_prev.values

    for i in range(n):
        zi = z_vals[i]
        zpi = z_prev_vals[i]

        if np.isnan(zi) or np.isnan(zpi):
            if en_largo:
                barras_en_pos += 1
            if en_corto:
                barras_en_pos += 1
            continue

        if en_largo:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            spread_barato = (zi < -umbral_entrada) and (zpi < -nivel_confirmacion)
            spread_caro = (zi > umbral_entrada) and (zpi > nivel_confirmacion)

            if spread_barato and not spread_caro:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif spread_caro and not spread_barato:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto