import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "min_disp": (0.001, 0.02, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_disp, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_disp, hold_max)

    z = ind["z"]
    desv = ind["desv"]

    valid = z.notna() & desv.notna() & (desv > min_disp)

    entradas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    valid_vals = valid.values
    idx = ind.index

    for i in range(len(idx)):
        zi = z_vals[i]
        vi = valid_vals[i]

        if en_largo:
            barras_en_pos += 1
            salir = (not np.isnan(zi) and zi > -umbral_z_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = (not np.isnan(zi) and zi < umbral_z_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if vi and zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif vi and zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto