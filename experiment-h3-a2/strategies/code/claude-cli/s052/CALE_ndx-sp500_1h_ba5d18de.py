import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desviacion = spread.rolling(window=ventana_z, min_periods=ventana_z).std()

    zscore = (spread - media) / desviacion

    dow = pd.Series(spread.index.dayofweek, index=spread.index)
    es_viernes = dow == 4
    es_lunes = dow == 0

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["es_viernes"] = es_viernes
    out["es_lunes"] = es_lunes

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, hold_bars):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, hold_bars)

    zscore = ind["zscore"]
    es_viernes = ind["es_viernes"]
    es_lunes = ind["es_lunes"]

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    stop_mult = 3.0 * umbral_z

    # Disparo de entrada: última barra de viernes con z por debajo/encima del umbral.
    # Detectamos el final de la sesión del viernes como la barra en la que
    # es_viernes es True y la siguiente barra ya no es viernes (o es fin de datos).
    es_viernes_arr = es_viernes.to_numpy()
    es_lunes_arr = es_lunes.to_numpy()
    z_arr = zscore.to_numpy()

    fin_sesion_viernes = np.zeros(n, dtype=bool)
    for i in range(n):
        if es_viernes_arr[i]:
            if i == n - 1 or not es_viernes_arr[i + 1]:
                fin_sesion_viernes[i] = True

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        z = z_arr[i]
        valido = not np.isnan(z)

        # Gestión de salidas primero (posiciones abiertas en barras anteriores)
        if en_largo:
            barras_en_pos += 1
            cruzo_cero = valido and z >= 0.0
            stop_extremo = valido and z < -stop_mult
            fin_por_tiempo = es_lunes_arr[i] and barras_en_pos >= hold_bars
            if cruzo_cero or stop_extremo or fin_por_tiempo:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0

        elif en_corto:
            barras_en_pos += 1
            cruzo_cero = valido and z <= 0.0
            stop_extremo = valido and z > stop_mult
            fin_por_tiempo = es_lunes_arr[i] and barras_en_pos >= hold_bars
            if cruzo_cero or stop_extremo or fin_por_tiempo:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        # Entradas: solo al cierre de la sesión del viernes, y solo si no hay posición abierta
        if fin_sesion_viernes[i] and valido and not en_largo and not en_corto:
            if z < -umbral_z:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif z > umbral_z:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto