import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hora_limite": (10, 15, "int"),
    "hold_max": (4, 48, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hora_limite, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / sigma.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hora_limite, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hora_limite, hold_max)
    z = ind["z"]
    idx = z.index

    hour = pd.Series(idx.hour, index=idx)
    puede_abrir = hour < hora_limite

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    puede_abrir_vals = puede_abrir.to_numpy()

    for i in range(len(idx)):
        zi = z_vals[i]
        if math.isnan(zi):
            continue

        if posicion == 0:
            if puede_abrir_vals[i] and zi < -umbral_z:
                posicion = 1
                barras_en_pos = 0
                entradas_largo.iloc[i] = True
            elif puede_abrir_vals[i] and zi > umbral_z:
                posicion = -1
                barras_en_pos = 0
                entradas_corto.iloc[i] = True

        elif posicion == 1:
            barras_en_pos += 1
            if (abs(zi) < umbral_salida) or (barras_en_pos >= hold_max):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if (abs(zi) < umbral_salida) or (barras_en_pos >= hold_max):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto