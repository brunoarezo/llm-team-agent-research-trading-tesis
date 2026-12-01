import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (40, 320, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 0.8, "float"),
    "drift_max": (0.5, 3.0, "float"),
    "hold_max": (15, 90, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, drift_max, hold_max):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])

    mean_short = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std_short = log_ratio.rolling(window=z_win, min_periods=z_win).std()
    zscore = (log_ratio - mean_short) / std_short.replace(0, np.nan)

    long_win = 2 * z_win
    mean_long = log_ratio.rolling(window=long_win, min_periods=long_win).mean()
    std_long = log_ratio.rolling(window=long_win, min_periods=long_win).std()
    drift = (mean_short - mean_long).abs() / std_long.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean_short"] = mean_short
    out["std_short"] = std_short
    out["zscore"] = zscore
    out["mean_long"] = mean_long
    out["std_long"] = std_long
    out["drift"] = drift
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, drift_max, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, drift_max, hold_max)
    z = ind["zscore"]
    drift = ind["drift"]

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(len(idx)):
        zi = z.iloc[i]
        di = drift.iloc[i]

        if pd.isna(zi) or pd.isna(di):
            continue

        if position == 0:
            if di <= drift_max and zi <= -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif di <= drift_max and zi >= z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_exit or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi <= z_exit or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto