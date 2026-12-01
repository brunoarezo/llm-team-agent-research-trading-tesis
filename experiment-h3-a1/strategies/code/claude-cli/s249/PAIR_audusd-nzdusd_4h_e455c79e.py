import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max)
    z = ind["z"]

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    n = len(z_vals)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_in:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_trade = 0
            elif zi > z_in:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if abs(zi) < z_out or bars_in_trade >= hold_max:
                salidas_largo.iat[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if abs(zi) < z_out or bars_in_trade >= hold_max:
                salidas_corto.iat[i] = True
                position = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto