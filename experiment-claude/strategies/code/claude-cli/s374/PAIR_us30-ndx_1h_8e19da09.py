import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_window": (50, 500, "int"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_window, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / std

    # Mediana histórica de la vol (desviación del residuo) hasta la barra
    # actual, sin usar información futura: expanding con ventana mínima
    # vol_window, pero acotada por rolling de vol_window*3 para evitar
    # que un valor de hace años domine (sigue siendo pasado, no futuro).
    vol_median = std.rolling(window=vol_window, min_periods=vol_window).median()

    out = pd.DataFrame(index=close_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["vol_median"] = vol_median
    out["vol_ok"] = std > vol_median

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, vol_window, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_window, hold_max)

    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    valid = z.notna() & ind["vol_median"].notna()

    position = 0  # 0 = sin posición, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    z_vals = z.values
    vol_ok_vals = vol_ok.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if vol_ok_vals[i] and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif vol_ok_vals[i] and zi > umbral_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if abs(zi) < umbral_salida or bars_in_position >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if abs(zi) < umbral_salida or bars_in_position >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto