import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desvio

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida)
    z = ind["zscore"]
    z_prev = z.shift(1)

    entradas_largo = (z < -umbral_z) & z.notna()
    entradas_corto = (z > umbral_z) & z.notna()

    # Salida: el z-score cruza el umbral_salida hacia el centro (viniendo de abajo)
    # o cruza hacia el signo contrario.
    salidas_largo = (
        ((z_prev < -umbral_salida) & (z >= -umbral_salida))
        | ((z_prev <= umbral_z) & (z > umbral_z))
    ) & z.notna() & z_prev.notna()

    salidas_corto = (
        ((z_prev > umbral_salida) & (z <= umbral_salida))
        | ((z_prev >= -umbral_z) & (z < -umbral_z))
    ) & z.notna() & z_prev.notna()

    # Garantizar exclusividad mutua entre las cuatro series
    entradas_corto = entradas_corto & ~entradas_largo
    salidas_corto = salidas_corto & ~salidas_largo
    salidas_largo = salidas_largo & ~entradas_largo & ~entradas_corto
    salidas_corto = salidas_corto & ~entradas_largo & ~entradas_corto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto