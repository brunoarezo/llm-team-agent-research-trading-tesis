import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (60, 400, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max):
    # df_a = usdchf, df_b = eurusd (orden fijado por el motor según INSTRUMENTOS)
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # spread sintético: log(usdchf) + log(eurusd) cancela el factor dólar
    spread = log_a + log_b

    mean = spread.rolling(window=z_win, min_periods=z_win).mean()
    std = spread.rolling(window=z_win, min_periods=z_win).std()

    zscore = (spread - mean) / std.replace(0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["log_usdchf"] = log_a
    out["log_eurusd"] = log_b
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max)
    zscore = ind["zscore"]

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if z < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif z > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(z) < z_exit or bars_in_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(z) < z_exit or bars_in_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto