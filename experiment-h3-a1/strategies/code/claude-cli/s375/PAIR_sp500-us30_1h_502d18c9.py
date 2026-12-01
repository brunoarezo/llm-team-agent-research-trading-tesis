import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "k_disp": (1.0, 3.0, "float"),
    "base_hold": (10, 100, "int"),
}


def _common_log_ratio(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)
    log_ratio = np.log(close_a / close_b)
    return idx, log_ratio


def indicators(df_a, df_b, n_z, z_in, z_out, k_disp, base_hold):
    idx, log_ratio = _common_log_ratio(df_a, df_b)

    mean = log_ratio.rolling(window=n_z, min_periods=n_z).mean()
    std = log_ratio.rolling(window=n_z, min_periods=n_z).std()
    zscore = (log_ratio - mean) / std

    disp_median = std.rolling(window=n_z, min_periods=n_z).median()
    disp_ratio = std / disp_median

    budget = (float(base_hold) / disp_ratio).clip(lower=1.0)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "disp_median": disp_median,
            "disp_ratio": disp_ratio,
            "budget": budget,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, k_disp, base_hold):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, k_disp, base_hold)
    idx = ind.index

    zscore = ind["zscore"].to_numpy()
    std = ind["std"].to_numpy()
    disp_median = ind["disp_median"].to_numpy()
    budget = ind["budget"].to_numpy()

    n = len(idx)
    long_entries = [False] * n
    long_exits = [False] * n
    short_entries = [False] * n
    short_exits = [False] * n

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_held = 0

    for i in range(n):
        z = zscore[i]
        s = std[i]
        dm = disp_median[i]
        bgt = budget[i]

        if np.isnan(z) or np.isnan(s) or np.isnan(dm) or np.isnan(bgt):
            continue

        calm = s < (k_disp * dm)

        if position == 0:
            if z < -z_in and calm:
                long_entries[i] = True
                position = 1
                bars_held = 0
            elif z > z_in and calm:
                short_entries[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            if z >= -z_out or bars_held >= bgt:
                long_exits[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if z <= z_out or bars_held >= bgt:
                short_exits[i] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(long_entries, index=idx, dtype=bool)
    salidas_largo = pd.Series(long_exits, index=idx, dtype=bool)
    entradas_corto = pd.Series(short_entries, index=idx, dtype=bool)
    salidas_corto = pd.Series(short_exits, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto