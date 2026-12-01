import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    spread_std_safe = spread_std.replace(0.0, np.nan)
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


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    # Decisión de la barra t basada en el z-score de la barra t-1 (ya cerrada).
    z = ind["zscore"].shift(1)

    idx = z.index
    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -entry_z:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_position = 0
            elif zi > entry_z:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_position = 0

        elif position == 1:
            bars_in_position += 1
            if abs(zi) < exit_z or bars_in_position >= hold_max:
                salidas_largo.iat[i] = True
                position = 0
                bars_in_position = 0

        elif position == -1:
            bars_in_position += 1
            if abs(zi) < exit_z or bars_in_position >= hold_max:
                salidas_corto.iat[i] = True
                position = 0
                bars_in_position = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto