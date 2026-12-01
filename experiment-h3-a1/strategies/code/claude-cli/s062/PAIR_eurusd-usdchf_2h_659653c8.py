import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    # df_a = eurusd, df_b = usdchf
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    # largo eurusd + largo usdchf = largo eurchf (dolar se cancela)
    log_spread = np.log(close_a) + np.log(close_b)

    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_spread.rolling(window=ventana, min_periods=ventana).std()
    desviacion_segura = desviacion.replace(0.0, np.nan)

    z = (log_spread - media) / desviacion_segura

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "z_entrada": z_entrada,
            "z_salida": z_salida,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    idx = ind.index
    z = ind["z"].values
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barra_entrada = -1

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barra_entrada = i
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barra_entrada = i

        elif posicion == 1:
            if abs(zi) < z_salida or (i - barra_entrada) >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barra_entrada = -1

        elif posicion == -1:
            if abs(zi) < z_salida or (i - barra_entrada) >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barra_entrada = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto