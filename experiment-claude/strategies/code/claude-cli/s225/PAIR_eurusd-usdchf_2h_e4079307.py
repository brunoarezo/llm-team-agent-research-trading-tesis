import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max):
    # df_a = eurusd, df_b = usdchf
    # log(eurusd) + log(usdchf) = log(eurchf sintético): el dólar se
    # cancela y queda el residuo idiosincrático franco-euro.
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z_bruto = (spread - media) / desv

    # Se desplaza una barra para que la decisión en la barra t use
    # únicamente información cerrada hasta la barra t-1 (sin lookahead).
    z = z_bruto.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z_bruto"] = z_bruto
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Estado de la posición del spread: 0 = plano, 1 = largo, -1 = corto.
    # Se necesita un recorrido secuencial porque la salida depende de
    # cuántas barras han pasado desde la entrada (hold_max).
    posicion = 0
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue

        posicion_inicio = posicion

        if posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        # Solo se evalúa una entrada nueva si ya se estaba plano al
        # inicio de la barra y sigue plano tras la posible salida:
        # así entradas y salidas nunca coinciden en la misma barra,
        # y largo/corto son mutuamente excluyentes.
        if posicion_inicio == 0 and posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto