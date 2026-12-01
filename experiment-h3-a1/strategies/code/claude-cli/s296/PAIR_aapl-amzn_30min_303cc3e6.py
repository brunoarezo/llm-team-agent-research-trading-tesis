import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _log_ratio(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    r = np.log(close_a) - np.log(close_b)
    return r


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    r = _log_ratio(df_a, df_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv

    out = pd.DataFrame(index=r.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    en_largo = False
    barras_en_largo = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if en_largo:
                barras_en_largo += 1
            continue

        if en_largo:
            barras_en_largo += 1
            debe_salir = (
                zi > -umbral_salida
                or barras_en_largo >= hold_max
                or zi < -umbral_stop
            )
            if debe_salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_largo = 0
            continue

        if zi < -umbral_entrada and zi >= -umbral_stop:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_largo = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto