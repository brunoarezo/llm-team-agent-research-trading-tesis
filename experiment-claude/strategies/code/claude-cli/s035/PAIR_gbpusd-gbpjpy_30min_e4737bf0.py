import pandas as pd
import numpy as np

# Estrategia de reversión de spread entre GBPUSD y GBPJPY (par A = gbpusd, par B = gbpjpy).
# El spread se modela como el log-ratio de los precios de cierre. Cuando ese log-ratio
# se aleja demasiado de su media móvil reciente (medido en desviaciones estándar, z-score),
# se asume que es fricción de ejecución entre dos venues del mismo bloque libra y se apuesta
# a la reversión hacia la media.

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_bars": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Log-ratio de las dos patas: proxy del spread entre gbpusd y gbpjpy.
    log_ratio = np.log(close_a) - np.log(close_b)

    # Media y desviación móviles calculadas solo con datos pasados y presentes
    # (rolling estándar, sin center=True ni min_periods menor a la ventana).
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desviacion

    df = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_bars):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_bars)
    zscore = ind["zscore"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_trade = 0

    z_values = zscore.to_numpy()

    for i in range(n):
        zi = z_values[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entrada:
                position = 1
                bars_in_trade = 0
                entradas_largo[i] = True
            elif zi > z_entrada:
                position = -1
                bars_in_trade = 0
                entradas_corto[i] = True

        elif position == 1:
            bars_in_trade += 1
            if zi >= -z_salida or bars_in_trade >= hold_bars:
                salidas_largo[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if zi <= z_salida or bars_in_trade >= hold_bars:
                salidas_corto[i] = True
                position = 0
                bars_in_trade = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto