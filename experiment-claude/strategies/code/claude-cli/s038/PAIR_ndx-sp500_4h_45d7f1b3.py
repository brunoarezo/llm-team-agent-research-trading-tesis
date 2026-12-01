import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_ruptura": (2.0, 5.0, "float"),
    "barras_max": (20, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_ruptura, barras_max):
    ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / std

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "std": std,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_ruptura, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_ruptura, barras_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z.iloc[i]

        if pd.isna(zi):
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
            if abs(zi) < umbral_salida or abs(zi) > umbral_ruptura or barras_en_posicion >= barras_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or abs(zi) > umbral_ruptura or barras_en_posicion >= barras_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto