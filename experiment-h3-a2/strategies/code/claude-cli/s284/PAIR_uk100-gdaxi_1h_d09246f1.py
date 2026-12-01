import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "z_ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, lookback, z_ventana, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(lookback)
    r_b = log_b - log_b.shift(lookback)

    d = r_a - r_b
    media = d.rolling(window=z_ventana, min_periods=z_ventana).mean()
    desv = d.rolling(window=z_ventana, min_periods=z_ventana).std()

    z = (d - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["media"] = media
    out["desv"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, lookback, z_ventana, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_ventana, z_entry, z_exit, hold_max)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion == 1:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        if posicion == 0:
            if zi <= -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 1
            elif zi >= z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 1
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto