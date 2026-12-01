import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 240, "int"),
    "umbral_entrada": (1.2, 3.0, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "barras_max": (8, 48, "int"),
    "umbral_stop": (2.5, 4.5, "float"),
}


def _asian_session_mask(index):
    horas = index.hour
    return (horas >= 0) & (horas < 7)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max, umbral_stop):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desvio.replace(0.0, np.nan)

    sesion_asia = pd.Series(_asian_session_mask(spread.index), index=spread.index)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["sesion_asia"] = sesion_asia
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max, umbral_stop)
    z = ind["z"]
    sesion_asia = ind["sesion_asia"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    asia_vals = sesion_asia.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        asia_i = bool(asia_vals[i])

        if np.isnan(zi):
            continue

        if posicion == 0:
            if asia_i and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif asia_i and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if posicion == 1:
                if abs(zi) <= umbral_salida:
                    salir = True
                elif zi < -umbral_stop:
                    salir = True
                elif barras_en_posicion >= barras_max:
                    salir = True

                if salir:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

            elif posicion == -1:
                if abs(zi) <= umbral_salida:
                    salir = True
                elif zi > umbral_stop:
                    salir = True
                elif barras_en_posicion >= barras_max:
                    salir = True

                if salir:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto