import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / std
    z_abs = z.abs()
    z_abs_prev = z_abs.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["z_abs"] = z_abs
    out["z_abs_prev"] = z_abs_prev
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    z_abs = ind["z_abs"]
    z_abs_prev = ind["z_abs_prev"]

    n = len(df_a.index)
    index = df_a.index

    dislocacion_creciente = (z_abs > z_abs_prev) & z_abs_prev.notna()

    raw_entradas_largo = (z <= -umbral_z) & dislocacion_creciente
    raw_entradas_corto = (z >= umbral_z) & dislocacion_creciente

    entradas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    raw_el = raw_entradas_largo.to_numpy()
    raw_ec = raw_entradas_corto.to_numpy()
    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        z_valido = not np.isnan(zi)

        if posicion == 0:
            if z_valido and raw_el[i] and not raw_ec[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z_valido and raw_ec[i] and not raw_el[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if (z_valido and abs(zi) <= umbral_salida) or (barras_en_posicion >= hold_max):
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if (z_valido and abs(zi) <= umbral_salida) or (barras_en_posicion >= hold_max):
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=index)
    salidas_largo = pd.Series(salidas_largo, index=index)
    entradas_corto = pd.Series(entradas_corto, index=index)
    salidas_corto = pd.Series(salidas_corto, index=index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto