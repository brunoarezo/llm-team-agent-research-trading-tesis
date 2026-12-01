import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "confirm_bars": (1, 10, "int"),
    "max_hold": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, confirm_bars, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = (log_a - log_b).rename("r")
    media = r.rolling(ventana).mean().rename("media")
    desv = r.rolling(ventana).std().rename("desv")
    z = ((r - media) / desv).rename("z")

    # variación del residuo respecto a hace confirm_bars barras (sin mirar al futuro)
    delta_r = (r - r.shift(confirm_bars)).rename("delta_r")

    out = pd.concat([r, media, desv, z, delta_r], axis=1)
    out.index = df_a.index
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, confirm_bars, max_hold):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, confirm_bars, max_hold)

    n = len(ind)
    z = ind["z"].to_numpy(copy=True)
    delta_r = ind["delta_r"].to_numpy(copy=True)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        zi = z[i]
        di = delta_r[i]

        if np.isnan(zi) or np.isnan(di):
            continue

        if position == 0:
            if zi < -entry_z and di < 0.0:
                entradas_largo[i] = True
                position = 1
                entry_bar = i
            elif zi > entry_z and di > 0.0:
                entradas_corto[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            held = i - entry_bar
            if abs(zi) < exit_z or held >= max_hold:
                salidas_largo[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            held = i - entry_bar
            if abs(zi) < exit_z or held >= max_hold:
                salidas_corto[i] = True
                position = 0
                entry_bar = -1

    idx = df_a.index
    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto