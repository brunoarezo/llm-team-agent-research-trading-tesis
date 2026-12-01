import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "z_stop": (2.5, 6.0, "float"),
}


def indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max, z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    desviacion = log_ratio.rolling(window=z_window, min_periods=z_window).std()
    zscore = (log_ratio - media) / desviacion

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, z_window, z_entrada, z_salida, hold_max, z_stop):
    ind = indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max, z_stop)
    z = ind["zscore"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_i = -1

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                entry_i = i
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                entry_i = i

        elif position == 1:
            barras_en_pos = i - entry_i
            salir = (zi >= -z_salida) or (zi <= -z_stop) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                position = 0
                entry_i = -1

        elif position == -1:
            barras_en_pos = i - entry_i
            salir = (zi <= z_salida) or (zi >= z_stop) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                position = 0
                entry_i = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto