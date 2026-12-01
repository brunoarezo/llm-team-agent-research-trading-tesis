import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    ratio = close_a / close_b
    log_ratio = np.log(ratio)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / std

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "log_ratio": log_ratio,
            "media_log_ratio": media,
            "std_log_ratio": std,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    idx = ind.index
    z = ind["z"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_values = z.values

    for i in range(len(idx)):
        zi = z_values[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto