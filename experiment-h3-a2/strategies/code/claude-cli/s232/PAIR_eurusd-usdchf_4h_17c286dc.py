import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_n": (10, 80, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_n, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    norm_a = close_a / close_a.shift(z_n)
    norm_b = close_b / close_b.shift(z_n)

    spread = np.log(norm_a / norm_b)

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, z_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, z_n, z_in, z_out, hold_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if zi < -z_in:
                posicion = 1
                barras_en_pos = 0
                entradas_largo.iloc[i] = True
            elif zi > z_in:
                posicion = -1
                barras_en_pos = 0
                entradas_corto.iloc[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto