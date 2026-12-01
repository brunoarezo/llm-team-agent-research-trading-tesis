import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_largo": (60, 180, "int"),
    "k_pata": (1.2, 4.0, "float"),
    "z_in": (1.2, 3.0, "float"),
    "z_stop": (0.8, 2.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, n_largo, k_pata, z_in, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    m = ratio.rolling(window=n_largo, min_periods=n_largo).mean()
    s = ratio.rolling(window=n_largo, min_periods=n_largo).std()
    z = (ratio - m) / s

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    one_leg = ret_a.abs() > (k_pata * ret_b.abs())

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media_larga"] = m
    out["desv_larga"] = s
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["dislocacion_una_pata"] = one_leg

    return out


def generate_signals(df_a, df_b, n_largo, k_pata, z_in, z_stop, hold_max):
    ind = indicators(df_a, df_b, n_largo, k_pata, z_in, z_stop, hold_max)
    z = ind["z"]
    one_leg = ind["dislocacion_una_pata"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_out = 0.0  # reversión completa al centro
    z_stop_nivel = z_in + z_stop

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    one_leg_vals = one_leg.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        ol = one_leg_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if ol and zi < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ol and zi > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if zi > -z_out:
                salir = True
            elif zi < -z_stop_nivel:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if zi < z_out:
                salir = True
            elif zi > z_stop_nivel:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto