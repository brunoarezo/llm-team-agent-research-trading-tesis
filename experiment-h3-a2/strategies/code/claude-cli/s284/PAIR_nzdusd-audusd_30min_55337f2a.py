import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "factor_calma": (0.8, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, factor_calma):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    ventana_calma = int(ventana * 4)
    mediana_desv = desv.rolling(window=ventana_calma, min_periods=ventana_calma).median()
    calmo = desv < (mediana_desv * factor_calma)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["calmo"] = calmo

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, factor_calma):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, factor_calma)
    z = ind["z"]
    calmo = ind["calmo"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & calmo.notna()

    z_vals = z.values
    calmo_vals = calmo.values
    valid_vals = valid.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        zi = z_vals[i]
        calmoi = calmo_vals[i]

        if posicion == 0:
            if calmoi and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif calmoi and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto