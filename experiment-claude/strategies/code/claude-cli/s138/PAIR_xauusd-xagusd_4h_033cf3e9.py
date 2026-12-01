import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (40, 220, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "max_hold": (10, 120, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    ratio = log_a - log_b

    media = ratio.rolling(window=z_win, min_periods=z_win).mean()
    desvio = ratio.rolling(window=z_win, min_periods=z_win).std()

    z = (ratio - media) / desvio

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = ratio
    out["media_ratio"] = media
    out["std_ratio"] = desvio
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, max_hold):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, max_hold)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi <= -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= z_exit or barras_en_pos >= max_hold:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= z_exit or barras_en_pos >= max_hold:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto