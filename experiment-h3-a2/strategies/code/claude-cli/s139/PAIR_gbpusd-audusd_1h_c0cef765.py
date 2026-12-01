import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "min_sigma": (0.0002, 0.01, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, min_sigma, hold_max):
    s = np.log(df_a["close"] / df_b["close"])
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / sigma

    out = pd.DataFrame(
        {
            "s": s,
            "media": media,
            "sigma": sigma,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, min_sigma, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, min_sigma, hold_max)
    z_vals = ind["z"].values
    sigma_vals = ind["sigma"].values
    n = len(z_vals)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        si = sigma_vals[i]
        valid = not (np.isnan(zi) or np.isnan(si))

        if state == 0:
            if valid and si > min_sigma and zi < -entry_z:
                entradas_largo[i] = True
                state = 1
                bars_in_trade = 0
            elif valid and si > min_sigma and zi > entry_z:
                entradas_corto[i] = True
                state = -1
                bars_in_trade = 0

        elif state == 1:
            bars_in_trade += 1
            reverted = valid and zi >= -exit_z
            timed_out = bars_in_trade >= hold_max
            if reverted or timed_out:
                salidas_largo[i] = True
                state = 0
                bars_in_trade = 0

        elif state == -1:
            bars_in_trade += 1
            reverted = valid and zi <= exit_z
            timed_out = bars_in_trade >= hold_max
            if reverted or timed_out:
                salidas_corto[i] = True
                state = 0
                bars_in_trade = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )