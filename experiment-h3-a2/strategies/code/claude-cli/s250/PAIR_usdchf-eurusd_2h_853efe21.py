import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    # df_a = usdchf, df_b = eurusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    s = log_a + log_b  # log(eurchf) sintetico

    media = s.rolling(ventana).mean()
    desv = s.rolling(ventana).std()
    z = (s - media) / desv

    rango_a = (df_a["high"] - df_a["low"])
    rango_b = (df_b["high"] - df_b["low"])
    rango_medio_a = rango_a.rolling(20).mean()
    rango_medio_b = rango_b.rolling(20).mean()
    mediana_rango_a = rango_a.rolling(200).median()
    mediana_rango_b = rango_b.rolling(200).median()

    actividad = (rango_medio_a > mediana_rango_a) & (rango_medio_b > mediana_rango_b)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["rango_medio_a"] = rango_medio_a
    out["rango_medio_b"] = rango_medio_b
    out["mediana_rango_a"] = mediana_rango_a
    out["mediana_rango_b"] = mediana_rango_b
    out["actividad"] = actividad
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    actividad = ind["actividad"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    act_vals = actividad.values
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if act_vals[i] and zi > umbral_entrada:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif act_vals[i] and zi < -umbral_entrada:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto