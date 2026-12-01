import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "min_sigma": (0.0005, 0.01, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_win, z_entrada, z_salida, min_sigma, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media_movil = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    sigma_movil = log_ratio.rolling(window=z_win, min_periods=z_win).std()

    z_score = (log_ratio - media_movil) / sigma_movil.replace(0, np.nan)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media_movil"] = media_movil
    out["sigma_movil"] = sigma_movil
    out["z_score"] = z_score
    out["amplitud_ok"] = sigma_movil > min_sigma

    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, min_sigma, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entrada, z_salida, min_sigma, hold_max)

    z = ind["z_score"]
    amplitud_ok = ind["amplitud_ok"].fillna(False)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    amp_vals = amplitud_ok.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            # sin dato valido: no se puede evaluar entrada/salida en esta barra
            if en_largo or en_corto:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if en_largo:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    en_largo = False
                    en_corto = False
                    barras_en_pos = 0
            continue

        if en_largo:
            barras_en_pos += 1
            if zi >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if zi <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if amp_vals[i]:
                if zi < -z_entrada:
                    entradas_largo.iloc[i] = True
                    en_largo = True
                    barras_en_pos = 0
                elif zi > z_entrada:
                    entradas_corto.iloc[i] = True
                    en_corto = True
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto