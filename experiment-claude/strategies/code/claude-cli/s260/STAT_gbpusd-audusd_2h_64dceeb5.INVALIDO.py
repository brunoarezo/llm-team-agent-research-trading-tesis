import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_win": (20, 150, "int"),       # ventana para media/desv/mediana del ratio
    "z_in": (1.0, 3.0, "float"),     # umbral de entrada en z-score
    "z_out": (0.0, 1.5, "float"),    # umbral de salida en z-score
    "amp_min": (0.001, 0.03, "float"),  # amplitud mínima relativa del residuo (std/mediana)
    "hold_max": (10, 150, "int"),    # barras máximas en posición
}


def indicators(df_a, df_b, n_win, z_in, z_out, amp_min, hold_max):
    ratio = df_a["close"] / df_b["close"]

    media = ratio.rolling(window=n_win, min_periods=n_win).mean()
    desv = ratio.rolling(window=n_win, min_periods=n_win).std()
    mediana = ratio.rolling(window=n_win, min_periods=n_win).median()

    z = (ratio - media) / desv.replace(0.0, np.nan)
    amplitud = desv / mediana.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["mediana"] = mediana
    out["z"] = z
    out["amplitud"] = amplitud
    return out


def generate_signals(df_a, df_b, n_win, z_in, z_out, amp_min, hold_max):
    ind = indicators(df_a, df_b, n_win, z_in, z_out, amp_min, hold_max)
    z = ind["z"].to_numpy()
    amp = ind["amplitud"].to_numpy()
    n = len(ind)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        ai = amp[i]
        if math.isnan(zi) or math.isnan(ai):
            continue

        if position == 0:
            if zi < -z_in and ai > amp_min:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in and ai > amp_min:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) < z_out or bars_in_pos >= hold_max:
                    salidas_largo[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) < z_out or bars_in_pos >= hold_max:
                    salidas_corto[i] = True
                    position = 0
                    bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=ind.index)
    salidas_largo = pd.Series(salidas_largo, index=ind.index)
    entradas_corto = pd.Series(entradas_corto, index=ind.index)
    salidas_corto = pd.Series(salidas_corto, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto