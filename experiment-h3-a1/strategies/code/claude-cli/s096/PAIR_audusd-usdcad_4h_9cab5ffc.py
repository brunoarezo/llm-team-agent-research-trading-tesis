import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lb": (30, 400, "int"),
    "z_win": (100, 500, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread(df_a, df_b, lb):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ret_a = log_a - log_a.shift(lb)
    ret_b = log_b - log_b.shift(lb)
    spread = ret_a + ret_b
    return spread


def indicators(df_a, df_b, lb, z_win, z_in, z_out, hold_max):
    spread = _spread(df_a, df_b, lb)
    media = spread.rolling(z_win, min_periods=z_win).mean()
    desv = spread.rolling(z_win, min_periods=z_win).std(ddof=0)
    desv_segura = desv.replace(0.0, np.nan)
    z = (spread - media) / desv_segura

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_in"] = z_in
    out["z_out"] = z_out
    return out


def generate_signals(df_a, df_b, lb, z_win, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, lb, z_win, z_in, z_out, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto