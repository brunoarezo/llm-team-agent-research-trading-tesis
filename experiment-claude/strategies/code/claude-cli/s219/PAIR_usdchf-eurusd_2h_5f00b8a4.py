import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    # df_a = usdchf, df_b = eurusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # log-spread = log(usdchf) + log(eurusd) == log(eurchf)
    spread = (log_a + log_b).astype(float)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (spread - media) / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # sin dato valido: no se puede evaluar entrada ni salida por umbral,
            # pero si estamos dentro de una posicion contamos el hold igualmente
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
            # reversion: z cruza por encima de -umbral_salida
            if zi > -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            # reversion simetrica para el lado corto: z cruza por debajo de +umbral_salida
            if zi < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            # sin posicion abierta: evaluar entradas (excluyentes entre si)
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto