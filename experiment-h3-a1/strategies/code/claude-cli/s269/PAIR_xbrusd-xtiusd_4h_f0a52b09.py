import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_anchor": (40, 500, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, n_anchor, z_entry, z_exit, z_stop, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b

    media = s.rolling(window=n_anchor, min_periods=n_anchor).mean()
    sigma = s.rolling(window=n_anchor, min_periods=n_anchor).std()

    z = (s - media) / sigma
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_anchor, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, n_anchor, z_entry, z_exit, z_stop, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if abs(zi) < z_exit:
                salir = True
            elif abs(zi) > z_stop:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto