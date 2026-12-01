import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 200, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    media_a = log_a.rolling(ventana_z).mean()
    std_a = log_a.rolling(ventana_z).std()
    z_a = (log_a - media_a) / std_a

    media_b = log_b.rolling(ventana_z).mean()
    std_b = log_b.rolling(ventana_z).std()
    z_b = (log_b - media_b) / std_b

    spread_z = z_a - z_b

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread_z"] = spread_z
    out["umbral_z_pos"] = umbral_z
    out["umbral_z_neg"] = -umbral_z
    out["umbral_salida_pos"] = umbral_salida
    out["umbral_salida_neg"] = -umbral_salida
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max)
    spread_z = ind["spread_z"]
    n = len(spread_z)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valores = spread_z.to_numpy()
    prev = np.full(n, np.nan)
    prev[1:] = valores[:-1]

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        z_prev = prev[i]
        z_now = valores[i]

        if np.isnan(z_prev) or np.isnan(z_now):
            continue

        if en_largo:
            barras_en_pos += 1
            cruza_salida = (z_prev < -umbral_salida) and (z_now >= -umbral_salida)
            if cruza_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            cruza_salida = (z_prev > umbral_salida) and (z_now <= umbral_salida)
            if cruza_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        cruza_bajo_umbral = (z_prev >= -umbral_z) and (z_now < -umbral_z)
        cruza_sobre_umbral = (z_prev <= umbral_z) and (z_now > umbral_z)

        if cruza_bajo_umbral:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_pos = 0
        elif cruza_sobre_umbral:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto