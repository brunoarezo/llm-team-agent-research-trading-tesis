import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _session_bar_index(idx):
    """Índice de barra dentro de cada sesión (0 = primera barra del día)."""
    dates = idx.normalize()
    df = pd.Series(range(len(idx)), index=idx)
    return df.groupby(dates).cumcount()


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    std = log_ratio.rolling(window=z_window, min_periods=z_window).std()

    zscore = (log_ratio - mean) / std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    bar_in_session = _session_bar_index(log_ratio.index)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["bar_in_session"] = bar_in_session

    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max)
    zscore = ind["zscore"]
    valid_bar = ind["bar_in_session"] >= 1

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_values = zscore.to_numpy()
    valid_values = valid_bar.to_numpy()

    for i in range(n):
        z = z_values[i]
        ok = valid_values[i]

        if position == 0:
            if ok and not math.isnan(z):
                if z < -z_entry:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif z > z_entry:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (not math.isnan(z) and z > -z_exit) or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (not math.isnan(z) and z < z_exit) or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto