import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 2.5, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (2.5, 4.5, "float"),
    "max_bars": (20, 150, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, max_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, max_bars):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, max_bars)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # sin dato válido: no se puede evaluar entrada/salida en esta barra
            if posicion != 0:
                bars_in_pos += 1
            continue

        if posicion == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                bars_in_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                bars_in_pos = 0
        elif posicion == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or abs(zi) > z_stop or bars_in_pos >= max_bars:
                salidas_largo.iloc[i] = True
                posicion = 0
                bars_in_pos = 0
        elif posicion == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or abs(zi) > z_stop or bars_in_pos >= max_bars:
                salidas_corto.iloc[i] = True
                posicion = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto