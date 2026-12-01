import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "vol_max": (1.0, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_max, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / sigma

    ventana_larga = ventana * 4
    mediana_sigma = sigma.rolling(window=ventana_larga, min_periods=ventana_larga).median()
    filtro_vol = sigma < (vol_max * mediana_sigma)

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["sigma"] = sigma
    df["z"] = z
    df["mediana_sigma"] = mediana_sigma
    df["filtro_vol"] = filtro_vol

    return df


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_max, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_max, hold_max)
    z = ind["z"]
    filtro_vol = ind["filtro_vol"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valido = z.notna() & filtro_vol.notna()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    filtro_vals = filtro_vol.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            if en_largo:
                barras_en_pos += 1
            if en_corto:
                barras_en_pos += 1
            continue

        zi = z_vals[i]
        fi = filtro_vals[i]

        if en_largo:
            barras_en_pos += 1
            if abs(zi) < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if abs(zi) < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if fi and zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif fi and zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto