import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "min_disp": (0.0005, 0.01, "float"),
    "hold_max": (5, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, min_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["min_disp"] = min_disp

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, min_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, min_disp, hold_max)
    z = ind["z"]
    desv = ind["desv"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    desv_vals = desv.to_numpy()

    dispersion_ok = np.zeros(n, dtype=bool)
    for i in range(n):
        d = desv_vals[i]
        if not math.isnan(d) and d > min_disp:
            dispersion_ok[i] = True

    valid = np.zeros(n, dtype=bool)
    for i in range(n):
        if not math.isnan(z_vals[i]) and dispersion_ok[i]:
            valid[i] = True

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            if en_largo:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    sal_l[i] = True
                    en_largo = False
                    barras_en_pos = 0
            elif en_corto:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    sal_c[i] = True
                    en_corto = False
                    barras_en_pos = 0
            continue

        zi = z_vals[i]

        if en_largo:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                sal_l[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                sal_c[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if zi < -umbral_z:
                ent_l[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi > umbral_z:
                ent_c[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto