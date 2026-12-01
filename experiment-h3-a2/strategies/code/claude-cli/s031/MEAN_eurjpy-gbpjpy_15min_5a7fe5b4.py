import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_bars": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std
    zscore_prev = zscore.shift(1)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "zscore_prev": zscore_prev,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_bars):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_bars)
    z = ind["zscore"]
    z_prev = ind["zscore_prev"]

    idx = z.index
    z_vals = z.values
    zp_vals = z_prev.values
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]
        zpi = zp_vals[i]

        if not (np.isfinite(zi) and np.isfinite(zpi)):
            continue

        if position == 0:
            if zi < -entry_z and zi > zpi:
                entradas_largo[i] = True
                position = 1
                bars_in_position = 0
            elif zi > entry_z and zi < zpi:
                entradas_corto[i] = True
                position = -1
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_signal = (abs(zi) < exit_z) or (bars_in_position >= max_bars)
            if position == 1 and exit_signal:
                salidas_largo[i] = True
                position = 0
                bars_in_position = 0
            elif position == -1 and exit_signal:
                salidas_corto[i] = True
                position = 0
                bars_in_position = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )