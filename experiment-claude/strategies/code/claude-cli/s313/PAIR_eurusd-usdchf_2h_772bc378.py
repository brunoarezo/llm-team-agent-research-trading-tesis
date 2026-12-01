import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    s = log_a + log_b
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    cruce_bajo = (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruce_alto = (z > umbral_entrada) & (z_prev <= umbral_entrada)

    valid = z.notna() & z_prev.notna()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cruce_bajo_vals = cruce_bajo.values
    cruce_alto_vals = cruce_alto.values
    valid_vals = valid.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cruce_bajo_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruce_alto_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto