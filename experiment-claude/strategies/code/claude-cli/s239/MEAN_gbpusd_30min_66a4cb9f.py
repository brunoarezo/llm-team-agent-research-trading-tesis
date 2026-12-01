import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_banda": (10, 60, "int"),
    "k_banda": (0.5, 3.0, "float"),
    "hora_ini": (0, 6, "int"),
    "ancho": (2, 8, "int"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, n_banda, k_banda, hora_ini, ancho, hold_max):
    close = df["close"]

    media = close.rolling(window=n_banda, min_periods=n_banda).mean()
    desv = close.rolling(window=n_banda, min_periods=n_banda).std()

    banda_inferior = media - k_banda * desv

    hora = pd.Series(df.index.hour, index=df.index)
    hora_fin = (hora_ini + ancho) % 24
    if hora_ini < hora_fin:
        en_ventana = (hora >= hora_ini) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_ini) | (hora < hora_fin)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inferior"] = banda_inferior
    out["en_ventana"] = en_ventana.astype(int)
    out["distancia_a_banda"] = close - banda_inferior
    return out


def generate_signals(df, n_banda, k_banda, hora_ini, ancho, hold_max):
    close = df["close"]
    ind = indicators(df, n_banda, k_banda, hora_ini, ancho, hold_max)

    media = ind["media"]
    banda_inferior = ind["banda_inferior"]
    en_ventana = ind["en_ventana"].astype(bool)

    datos_validos = media.notna() & banda_inferior.notna()

    condicion_entrada = en_ventana & (close < banda_inferior) & datos_validos

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    cond_arr = condicion_entrada.to_numpy()
    close_arr = close.to_numpy()
    media_arr = media.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir_por_media = (not np.isnan(media_arr[i])) and (close_arr[i] > media_arr[i])
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_media or salir_por_tiempo:
                salidas[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_arr[i]:
                entradas[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entradas = pd.Series(entradas, index=df.index)
    salidas = pd.Series(salidas, index=df.index)

    return entradas, salidas