import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_win": (50, 300, "int"),
    "z_in": (0.5, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ma_win, z_in, z_out, hold_max):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    ma = log_ratio.rolling(ma_win, min_periods=ma_win).mean()
    std = log_ratio.rolling(ma_win, min_periods=ma_win).std(ddof=0)
    std_safe = std.replace(0.0, np.nan)
    zscore = (log_ratio - ma) / std_safe

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["ma"] = ma
    out["std"] = std
    out["zscore"] = zscore
    out["z_in"] = z_in
    out["z_out"] = z_out
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ma_win, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ma_win, z_in, z_out, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(z)
    z_vals = z.to_numpy()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
                if bars_in_pos >= hold_max:
                    if position == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            continue

        if position == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi > -z_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi < z_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto