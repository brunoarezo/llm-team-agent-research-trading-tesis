import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "move_n": (3, 30, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, move_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    desv = spread.rolling(window=z_n, min_periods=z_n).std()
    z = (spread - media) / desv

    ret_a = close_a.pct_change(periods=move_n)
    ret_b = close_b.pct_change(periods=move_n)

    origen_tsla = ret_b.abs() > ret_a.abs()

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["origen_tsla"] = origen_tsla
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, move_n, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, move_n, hold_max)
    z = ind["z"]
    origen_tsla = ind["origen_tsla"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    origen_vals = origen_tsla.to_numpy()

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        oi = origen_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_entry and oi:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entry and oi:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=z.index)
    salidas_largo = pd.Series(salidas_largo_vals, index=z.index)
    entradas_corto = pd.Series(entradas_corto_vals, index=z.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto