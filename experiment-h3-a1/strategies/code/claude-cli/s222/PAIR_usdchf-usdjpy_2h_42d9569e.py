import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 120, "int"),
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_zscore(df_a, df_b, lookback, z_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a - log_a.shift(lookback)
    ret_b = log_b - log_b.shift(lookback)

    spread = ret_a - ret_b

    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    return spread, mean, std, zscore


def indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, hold_max):
    spread, mean, std, zscore = _spread_zscore(df_a, df_b, lookback, z_n)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = np.log(df_a["close"]) - np.log(df_a["close"]).shift(lookback)
    out["ret_b"] = np.log(df_b["close"]) - np.log(df_b["close"]).shift(lookback)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, lookback, z_n, z_entry, z_exit, hold_max):
    _, _, _, zscore = _spread_zscore(df_a, df_b, lookback, z_n)

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    state = 0
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            # sin datos suficientes: no se puede evaluar señal en esta barra
            if state != 0:
                bars_in_pos += 1
            continue

        if state == 0:
            if z <= -z_entry:
                entradas_largo.iat[i] = True
                state = 1
                bars_in_pos = 0
            elif z >= z_entry:
                entradas_corto.iat[i] = True
                state = -1
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if abs(z) <= z_exit or bars_in_pos >= hold_max:
                salidas_largo.iat[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if abs(z) <= z_exit or bars_in_pos >= hold_max:
                salidas_corto.iat[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto