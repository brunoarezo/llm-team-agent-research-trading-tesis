import numpy as np
import pandas as pd

# Contrato de parámetros libres. Los cuatro modifican las entradas o las salidas:
#   z_window  -> tamaño de la ventana usada para media/desvío del spread (cambia el zscore -> entradas y salidas)
#   z_entry   -> umbral de entrada (spread barato / caro)
#   z_exit    -> banda de reversión a la media que dispara la salida
#   hold_max  -> número máximo de barras en posición antes de forzar la salida
PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    # df_a = eurjpy, df_b = audjpy
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    spread_std = spread.rolling(window=z_window, min_periods=z_window).std()
    spread_std_safe = spread_std.mask(spread_std <= 0)

    zscore = (spread - spread_mean) / spread_std_safe

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max)
    z = ind["zscore"].values
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (largo eurjpy / corto audjpy), -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z[i]
        if not np.isfinite(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_held = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            if zi >= -z_exit or bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if zi <= z_exit or bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto