import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    # Cruce del umbral de entrada desde dentro de la banda (barra previa dentro, actual fuera)
    cruce_bajista = (z_prev >= -umbral_entrada) & (z < -umbral_entrada)   # spread barato -> largo spread
    cruce_alcista = (z_prev <= umbral_entrada) & (z > umbral_entrada)    # spread caro -> corto spread

    dentro_salida = z.abs() < umbral_salida

    valid = z.notna() & z_prev.notna()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cruce_bajista_vals = cruce_bajista.values
    cruce_alcista_vals = cruce_alcista.values
    dentro_salida_vals = dentro_salida.values
    valid_vals = valid.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 1:
            barras_en_pos += 1
            if dentro_salida_vals[i] or barras_en_pos >= hold_max:
                sl[i] = True
                position = 0
                barras_en_pos = 0
        elif position == -1:
            barras_en_pos += 1
            if dentro_salida_vals[i] or barras_en_pos >= hold_max:
                sc[i] = True
                position = 0
                barras_en_pos = 0

        if position == 0:
            if cruce_bajista_vals[i]:
                el[i] = True
                position = 1
                barras_en_pos = 0
            elif cruce_alcista_vals[i]:
                ec[i] = True
                position = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=z.index)
    salidas_largo = pd.Series(sl, index=z.index)
    entradas_corto = pd.Series(ec, index=z.index)
    salidas_corto = pd.Series(sc, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto