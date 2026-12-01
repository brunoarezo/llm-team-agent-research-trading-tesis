import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
    "hora_fuera_inicio": (14, 22, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, hora_fuera_inicio):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    # Media y desviacion sobre 'ventana' barras CERRADAS, excluyendo la barra actual:
    # shift(1) desplaza la serie un paso, de forma que el rolling en t usa
    # exclusivamente valores de t-ventana .. t-1.
    media = log_spread.shift(1).rolling(window=ventana, min_periods=ventana).mean()
    desv = log_spread.shift(1).rolling(window=ventana, min_periods=ventana).std()

    z = (log_spread - media) / desv

    hora_utc = pd.Series(log_spread.index.hour, index=log_spread.index)
    fuera_londres = (hora_utc >= hora_fuera_inicio) | (hora_utc < 7)

    df = pd.DataFrame(index=log_spread.index)
    df["spread"] = log_spread
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["hora_utc"] = hora_utc
    df["fuera_londres"] = fuera_londres.astype(bool)
    df["umbral_entrada"] = float(z_entrada)
    df["umbral_salida"] = float(z_salida)
    df["hold_max"] = int(hold_max)

    return df


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, hora_fuera_inicio):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, hora_fuera_inicio)

    idx = ind.index
    n = len(idx)
    z = ind["z"].to_numpy()
    fuera = ind["fuera_londres"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barra_entrada = -1

    for i in range(n):
        zi = z[i]

        if np.isnan(zi):
            continue

        if estado == 0:
            if fuera[i] and zi < -z_entrada:
                entradas_largo[i] = True
                estado = 1
                barra_entrada = i
            elif fuera[i] and zi > z_entrada:
                entradas_corto[i] = True
                estado = -1
                barra_entrada = i
        elif estado == 1:
            barras_transcurridas = i - barra_entrada
            if abs(zi) < z_salida or barras_transcurridas >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barra_entrada = -1
        elif estado == -1:
            barras_transcurridas = i - barra_entrada
            if abs(zi) < z_salida or barras_transcurridas >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barra_entrada = -1

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto