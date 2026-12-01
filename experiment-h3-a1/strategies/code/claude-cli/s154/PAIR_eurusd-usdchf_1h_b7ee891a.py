import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.2, "float"),
    "hold_max": (10, 300, "int"),
}


def _log_spread(df_a, df_b):
    # eurusd (df_a) + log(usdchf) (df_b), ya que usdchf está invertido:
    # log(eurusd) + log(usdchf) = log(eurusd * usdchf) = log(eurchf)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a + log_b
    return s


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    s = _log_spread(df_a, df_b)

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    # Usamos solo información hasta la barra cerrada anterior para evitar
    # cualquier fuga: la media/desv/z de la barra actual se calculan con
    # el spread ya conocido en barras cerradas hasta t (rolling estándar
    # de pandas no incluye datos futuros, es válido usarlo tal cual porque
    # el valor en t usa s[t-ventana+1..t], todos ya observados en t).
    z = (s - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max)
    z = ind["z"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # Sin z válido (arranque de la ventana): no se opera, pero si ya
            # había posición abierta, seguimos contando barras de holding.
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto