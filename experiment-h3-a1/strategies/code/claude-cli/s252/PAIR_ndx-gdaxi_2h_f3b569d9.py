import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    prev_signal_zone = False  # True si la barra anterior ya estaba en |z| > entry_z
    position = 0  # 0: plano, 1: largo spread, -1: corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            prev_signal_zone = False
            if position != 0:
                bars_in_pos += 1
            continue

        cheap = zi < -entry_z
        expensive = zi > entry_z
        in_signal_zone = cheap or expensive

        if position == 0:
            if cheap and not prev_signal_zone:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive and not prev_signal_zone:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) < exit_z or bars_in_pos >= hold_max:
                    salidas_largo.iat[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) < exit_z or bars_in_pos >= hold_max:
                    salidas_corto.iat[i] = True
                    position = 0
                    bars_in_pos = 0

        prev_signal_zone = in_signal_zone

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto