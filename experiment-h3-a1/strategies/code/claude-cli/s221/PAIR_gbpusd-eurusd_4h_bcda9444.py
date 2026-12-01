import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_window": (30, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (6, 60, "int"),
}


def _zscore(df_a, df_b, lookback, z_window):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_acum_a = log_a - log_a.shift(lookback)
    ret_acum_b = log_b - log_b.shift(lookback)

    spread = ret_acum_a - ret_acum_b

    mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    std = spread.rolling(window=z_window, min_periods=z_window).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    return spread, mean, std, z


def indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    spread, mean, std, z = _zscore(df_a, df_b, lookback, z_window)

    out = pd.DataFrame(index=df_a.index)
    out["ret_acum_a"] = np.log(df_a["close"]) - np.log(df_a["close"]).shift(lookback)
    out["ret_acum_b"] = np.log(df_b["close"]) - np.log(df_b["close"]).shift(lookback)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    _, _, _, z = _zscore(df_a, df_b, lookback, z_window)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    position = 0
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # Sin dato válido: no se puede evaluar entrada/salida en esta barra.
            if position != 0:
                bars_in_position += 1
            continue

        if position == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if abs(zi) < z_exit or bars_in_position >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if abs(zi) < z_exit or bars_in_position >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto