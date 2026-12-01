import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entrada_z": (1.0, 3.0, "float"),
    "salida_z": (0.0, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, entrada_z, salida_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media_movil = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion_movil = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    desviacion_segura = desviacion_movil.replace(0.0, np.nan)
    zscore = (spread - media_movil) / desviacion_segura

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_movil": media_movil,
            "desviacion_movil": desviacion_movil,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entrada_z, salida_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entrada_z, salida_z, hold_max)
    z = ind["zscore"]

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_posicion = 0

    z_vals = z.values

    for i in range(len(z_vals)):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if en_largo:
            barras_en_posicion += 1
            if zi >= -salida_z or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_posicion = 0
            continue

        if en_corto:
            barras_en_posicion += 1
            if zi <= salida_z or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_posicion = 0
            continue

        if zi < -entrada_z:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_posicion = 0
        elif zi > entrada_z:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto