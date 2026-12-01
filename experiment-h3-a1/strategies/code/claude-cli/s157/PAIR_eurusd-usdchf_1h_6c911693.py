import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # s_t = log(eurusd) + log(usdchf): al ir usdchf invertido respecto al
    # euro, la suma cancela el dolar y aproxima log(eurchf).
    spread = log_a + log_b

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = spread.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max)
    z = ind["z"]
    n = len(z)

    z_prev = z.shift(1)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()

    en_largo = np.zeros(n, dtype=bool)
    en_corto = np.zeros(n, dtype=bool)
    entr_largo = np.zeros(n, dtype=bool)
    sal_largo = np.zeros(n, dtype=bool)
    entr_corto = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zp = z_prev_vals[i]

        if np.isnan(zi) or np.isnan(zp):
            continue

        if posicion == 0:
            # Entrada largo: cruce hacia abajo de -z_entrada
            if zp >= -z_entrada and zi < -z_entrada:
                entr_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            # Entrada corto: cruce hacia arriba de +z_entrada
            elif zp <= z_entrada and zi > z_entrada:
                entr_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= hold_max:
                sal_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= hold_max:
                sal_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo[:] = entr_largo
    salidas_largo[:] = sal_largo
    entradas_corto[:] = entr_corto
    salidas_corto[:] = sal_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto