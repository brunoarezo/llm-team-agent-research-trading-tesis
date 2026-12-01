import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z_score = (log_ratio - media) / desviacion

    salida_col = pd.Series(umbral_salida_z, index=log_ratio.index)
    entrada_col = pd.Series(umbral_z, index=log_ratio.index)

    out = pd.DataFrame({
        "log_ratio": log_ratio,
        "media": media,
        "desviacion": desviacion,
        "z_score": z_score,
        "umbral_entrada": entrada_col,
        "umbral_salida": salida_col,
    })
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max)
    z = ind["z_score"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    valido = ~np.isnan(z_vals)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valido[i]:
            continue

        zi = z_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            if zi >= -umbral_salida_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= umbral_salida_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto