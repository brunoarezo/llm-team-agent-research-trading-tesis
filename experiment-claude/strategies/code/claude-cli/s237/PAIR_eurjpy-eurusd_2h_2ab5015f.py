import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - mean) / std.replace(0, np.nan)

    std_rank = std.rolling(window=ventana, min_periods=ventana).rank(pct=True)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["std_rank"] = std_rank

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max)
    zscore = ind["zscore"]
    std_rank = ind["std_rank"]

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    vol_filter_min = 0.20

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = zscore.to_numpy()
    rank_vals = std_rank.to_numpy()

    for i in range(n):
        z = z_vals[i]
        r = rank_vals[i]

        if np.isnan(z) or np.isnan(r):
            continue

        if position == 0:
            vol_ok = r >= vol_filter_min
            if vol_ok and z <= -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_ok and z >= entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            force_exit_time = bars_in_pos >= hold_max

            if position == 1:
                force_exit_stop = z <= -stop_z
                revert_exit = abs(z) <= exit_z
                if revert_exit or force_exit_time or force_exit_stop:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                force_exit_stop = z >= stop_z
                revert_exit = abs(z) <= exit_z
                if revert_exit or force_exit_time or force_exit_stop:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto