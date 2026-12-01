import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (10, 100, "int"),
    "umbral_ruptura": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, umbral_ruptura):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    desviacion_segura = desviacion.replace(0.0, np.nan)

    zscore = (log_ratio - media) / desviacion_segura

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
        },
        index=log_ratio.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, umbral_ruptura):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, umbral_ruptura)
    z = ind["zscore"]
    idx = z.index
    n = len(z)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= max_barras or zi <= -umbral_ruptura:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= max_barras or zi >= umbral_ruptura:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto