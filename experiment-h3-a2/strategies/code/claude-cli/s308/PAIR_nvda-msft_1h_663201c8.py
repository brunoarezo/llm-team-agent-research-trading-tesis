import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _compute_z(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ratio = log_a - log_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / std
    std_mediana = std.rolling(window=200, min_periods=1).median()
    return ratio, media, std, z, std_mediana


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    ratio, media, std, z, std_mediana = _compute_z(df_a, df_b, ventana)
    df = pd.DataFrame(index=df_a.index)
    df["ratio"] = ratio
    df["media_ratio"] = media
    df["std_ratio"] = std
    df["z"] = z
    df["std_mediana_200"] = std_mediana
    df["std_suficiente"] = std > std_mediana
    return df


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    ratio, media, std, z, std_mediana = _compute_z(df_a, df_b, ventana)

    n = len(z)
    z_vals = z.to_numpy()
    std_vals = std.to_numpy()
    std_med_vals = std_mediana.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi) and not np.isnan(std_vals[i]) and not np.isnan(std_med_vals[i])
        std_suficiente = valido and (std_vals[i] > std_med_vals[i])

        if posicion == 0:
            if valido and std_suficiente and zi < -umbral_z_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif valido and std_suficiente and zi > umbral_z_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if (valido and abs(zi) < umbral_z_salida) or (barras_en_posicion >= hold_max):
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if (valido and abs(zi) < umbral_z_salida) or (barras_en_posicion >= hold_max):
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    idx = df_a.index
    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto