import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (50, 300, "int"),
    "umbral_entrada": (1.0, 3.5, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "desv_min_mult": (0.2, 0.8, "float"),
}


def _spread_z(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    log_spread = np.log(close_a) - np.log(close_b)

    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_spread.rolling(window=ventana, min_periods=ventana).std()

    z = (log_spread - media) / desviacion

    desv_mediana = desviacion.rolling(window=500, min_periods=ventana).median()

    return log_spread, media, desviacion, z, desv_mediana


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, desv_min_mult):
    log_spread, media, desviacion, z, desv_mediana = _spread_z(df_a, df_b, ventana)

    out = pd.DataFrame(index=log_spread.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["desv_valida"] = desviacion > (desv_min_mult * desv_mediana)

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, desv_min_mult):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, desv_min_mult)

    z = ind["z"]
    desv_valida = ind["desv_valida"].fillna(False)

    z_valid = z.notna()

    cond_barata = (z < -umbral_entrada) & desv_valida & z_valid
    cond_cara = (z > umbral_entrada) & desv_valida & z_valid
    cond_neutra = (z.abs() < umbral_salida) & z_valid

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    barata_vals = cond_barata.values
    cara_vals = cond_cara.values
    neutra_vals = cond_neutra.values
    valid_vals = z_valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if posicion == 0:
            if barata_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cara_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if neutra_vals[i] or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if neutra_vals[i] or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto