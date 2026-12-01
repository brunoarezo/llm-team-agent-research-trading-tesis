import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 240, "int"),
    "umbral_entrada": (1.2, 2.8, "float"),
    "umbral_salida": (0.2, 0.9, "float"),
    "umbral_stop": (2.6, 4.2, "float"),
    "max_barras": (15, 60, "int"),
}


def _sesion_asiatica(index):
    horas = index.hour
    return (horas >= 0) & (horas < 8)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    delta_z = z.diff()
    delta_z_prev = delta_z.shift(1)
    desacelerando = delta_z.abs() < delta_z_prev.abs()

    en_asia = pd.Series(_sesion_asiatica(idx), index=idx)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["delta_z"] = delta_z
    out["desacelerando"] = desacelerando
    out["en_sesion_asiatica"] = en_asia

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras)
    idx = ind.index

    z = ind["z"]
    desacelerando = ind["desacelerando"].fillna(False)
    en_asia = ind["en_sesion_asiatica"].fillna(False)

    z_valido = z.notna()

    condicion_barata = (z < -umbral_entrada) & desacelerando & en_asia & z_valido
    condicion_cara = (z > umbral_entrada) & desacelerando & en_asia & z_valido

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    barata_vals = condicion_barata.values
    cara_vals = condicion_cara.values

    for i in range(len(idx)):
        zi = z_vals[i]
        z_ok = not (zi != zi)  # not NaN

        salida_largo_i = False
        salida_corto_i = False

        if en_largo:
            barras_en_pos += 1
            if z_ok and (abs(zi) < umbral_salida or zi <= -umbral_stop):
                salida_largo_i = True
            elif barras_en_pos >= max_barras:
                salida_largo_i = True

        if en_corto:
            barras_en_pos += 1
            if z_ok and (abs(zi) < umbral_salida or zi >= umbral_stop):
                salida_corto_i = True
            elif barras_en_pos >= max_barras:
                salida_corto_i = True

        if salida_largo_i:
            salidas_largo.iloc[i] = True
            en_largo = False
            barras_en_pos = 0

        if salida_corto_i:
            salidas_corto.iloc[i] = True
            en_corto = False
            barras_en_pos = 0

        if not en_largo and not en_corto:
            if barata_vals[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif cara_vals[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto