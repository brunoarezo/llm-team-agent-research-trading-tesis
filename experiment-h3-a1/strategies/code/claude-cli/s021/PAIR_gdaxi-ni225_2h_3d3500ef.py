import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (40, 300, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, n_z, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)
    spread_mean = log_spread.rolling(window=n_z, min_periods=n_z).mean()
    spread_std = log_spread.rolling(window=n_z, min_periods=n_z).std()

    zscore = (log_spread - spread_mean) / spread_std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_z, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, n_z, umbral_entrada, umbral_salida, hold_max)
    zscore = ind["zscore"].to_numpy()
    n = len(zscore)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_idx = -1

    for i in range(n):
        z = zscore[i]
        if np.isnan(z):
            continue

        if position == 0:
            if z < -umbral_entrada:
                entradas_largo[i] = True
                position = 1
                entry_idx = i
            elif z > umbral_entrada:
                entradas_corto[i] = True
                position = -1
                entry_idx = i

        elif position == 1:
            bars_held = i - entry_idx
            if z > -umbral_salida or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                entry_idx = -1

        elif position == -1:
            bars_held = i - entry_idx
            if z < umbral_salida or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                entry_idx = -1

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )