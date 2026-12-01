import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "disp_pct": (0.2, 0.8, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, disp_pct, max_hold):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a / close_b)
    mean = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    std = log_ratio.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    zscore = (log_ratio - mean) / std

    # Umbral de dispersión mínima: percentil disp_pct de la propia historia
    # de la desviación estándar, calculado de forma causal (expanding),
    # exigiendo suficiente historial antes de considerarlo fiable.
    disp_threshold = std.expanding(min_periods=z_n * 2).quantile(disp_pct)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "disp_threshold": disp_threshold,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, disp_pct, max_hold):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, disp_pct, max_hold)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = ind["zscore"].values
    std = ind["std"].values
    disp_threshold = ind["disp_threshold"].values

    valid = (
        ~np.isnan(z) & ~np.isnan(std) & ~np.isnan(disp_threshold)
    )
    disp_ok = valid & (std > disp_threshold)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_i = -1

    for i in range(n):
        if not valid[i]:
            continue
        zi = z[i]

        if position == 0:
            if zi <= -z_entry and disp_ok[i]:
                position = 1
                entry_i = i
                entradas_largo.iloc[i] = True
            elif zi >= z_entry and disp_ok[i]:
                position = -1
                entry_i = i
                entradas_corto.iloc[i] = True

        elif position == 1:
            held = i - entry_i
            if zi >= -z_exit or held >= max_hold:
                salidas_largo.iloc[i] = True
                position = 0
                entry_i = -1

        elif position == -1:
            held = i - entry_i
            if zi <= z_exit or held >= max_hold:
                salidas_corto.iloc[i] = True
                position = 0
                entry_i = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto