import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (20, 150, "int"),
    "k": (1.0, 3.0, "float"),
    "h": (4, 24, "int"),
}


def indicators(df, N, k, h):
    close = df["close"]

    media = close.rolling(window=N, min_periods=N).mean()
    desvio = close.rolling(window=N, min_periods=N).std(ddof=0)
    nivel = media + k * desvio

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desvio"] = desvio
    out["nivel"] = nivel
    out["close"] = close
    return out


def generate_signals(df, N, k, h):
    close = df["close"]
    idx = df.index

    ind = indicators(df, N, k, h)
    media = ind["media"]
    nivel = ind["nivel"]

    close_prev = close.shift(1)
    nivel_prev = nivel.shift(1)

    cruce_bruto = (close > nivel) & (close_prev <= nivel_prev) & nivel.notna() & nivel_prev.notna()

    # hora de broker: 00:00 identificado por el componente de hora del índice
    hora = pd.Series(idx.hour, index=idx)
    es_medianoche = hora == 0

    n = len(df)
    cruce_arr = cruce_bruto.to_numpy()
    es_medianoche_arr = es_medianoche.to_numpy()
    close_arr = close.to_numpy()
    nivel_arr = nivel.to_numpy()
    media_arr = media.to_numpy()

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    ultimo_disparo = -10**9  # índice de la última señal generada (bloqueo de reentrada)
    en_posicion = False
    barra_entrada = -1

    for i in range(n):
        # --- Gestión de salidas si estamos en posición ---
        if en_posicion:
            condicion_salida = False
            if not np.isnan(media_arr[i]) and close_arr[i] < media_arr[i]:
                condicion_salida = True
            if (i - barra_entrada) >= h:
                condicion_salida = True

            if condicion_salida:
                if not es_medianoche_arr[i]:
                    salidas[i] = True
                    en_posicion = False
                    barra_entrada = -1
                else:
                    # diferir la salida a la primera barra posterior no medianoche
                    j = i + 1
                    while j < n and es_medianoche_arr[j]:
                        j += 1
                    if j < n:
                        salidas[j] = True
                    en_posicion = False
                    barra_entrada = -1
                    # evitar reevaluar entradas mientras se procesa esta barra
                    continue

        # --- Deteccion de senal de cruce con bloqueo de reentrada de 5 barras ---
        if not en_posicion and cruce_arr[i] and (i - ultimo_disparo) > 5:
            ultimo_disparo = i
            if not es_medianoche_arr[i]:
                entradas[i] = True
                en_posicion = True
                barra_entrada = i
            else:
                # retardo maximo de una barra: solo la barra siguiente operable
                j = i + 1
                if j < n and not es_medianoche_arr[j] and close_arr[j] > nivel_arr[i]:
                    entradas[j] = True
                    en_posicion = True
                    barra_entrada = j
                # si no cumple, la senal se descarta

    entries = pd.Series(entradas, index=idx)
    exits = pd.Series(salidas, index=idx)
    return entries, exits