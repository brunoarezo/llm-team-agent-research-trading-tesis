import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_larga": (40, 400, "int"),
    "d": (0.5, 6.0, "float"),
    "hold_max": (10, 240, "int"),
}


def indicators(df_a, df_b, n_larga, d, hold_max):
    spread = df_a["close"] - df_b["close"]
    media_larga = spread.rolling(window=n_larga, min_periods=n_larga).mean()

    banda_superior = media_larga + d
    banda_inferior = media_larga - d

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_larga"] = media_larga
    out["banda_superior"] = banda_superior
    out["banda_inferior"] = banda_inferior
    out["barato"] = spread < banda_inferior
    out["caro"] = spread > banda_superior

    return out


def generate_signals(df_a, df_b, n_larga, d, hold_max):
    ind = indicators(df_a, df_b, n_larga, d, hold_max)
    spread = ind["spread"]
    media_larga = ind["media_larga"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = media_larga.notna()

    spread_vals = spread.values
    media_vals = media_larga.values
    barato_vals = ind["barato"].values
    caro_vals = ind["caro"].values
    valid_vals = valid.values

    # posicion: 0 = plano, 1 = largo spread, -1 = corto spread
    posicion = 0
    barras_en_posicion = 0

    # Para detectar el cruce de retorno a la media se necesita el signo
    # respecto a media_larga en la barra anterior mientras se está en posicion.
    signo_prev = 0.0  # spread - media_larga en la barra anterior (solo relevante si posicion != 0)

    for i in range(n):
        if not valid_vals[i]:
            continue

        diff = spread_vals[i] - media_vals[i]

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
                signo_prev = diff
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
                signo_prev = diff
        else:
            barras_en_posicion += 1
            cruzo_media = False

            if posicion == 1:
                # estabamos por debajo de media_larga (diff previo negativo);
                # retorno cuando diff >= 0
                if signo_prev < 0 and diff >= 0:
                    cruzo_media = True
            elif posicion == -1:
                if signo_prev > 0 and diff <= 0:
                    cruzo_media = True

            agoto_hold = barras_en_posicion >= hold_max

            if cruzo_media or agoto_hold:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                signo_prev = 0.0
            else:
                signo_prev = diff

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto