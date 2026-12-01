import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_anclaje": (20, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana_anclaje, umbral_z, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(ventana_anclaje).mean().shift(1)
    desviacion = log_ratio.rolling(ventana_anclaje).std().shift(1)

    z = (log_ratio.shift(1) - media) / desviacion

    ventana_amplitud = ventana_anclaje * 3
    mediana_desv = desviacion.rolling(ventana_amplitud).median()
    amplitud_suficiente = desviacion > mediana_desv

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["amplitud_suficiente"] = amplitud_suficiente

    return out


def generate_signals(df_a, df_b, ventana_anclaje, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_anclaje, umbral_z, umbral_salida, hold_max)

    z = ind["z"]
    amplitud_suficiente = ind["amplitud_suficiente"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    amp_vals = amplitud_suficiente.to_numpy()

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        ampi = amp_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_z and ampi:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z and ampi:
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