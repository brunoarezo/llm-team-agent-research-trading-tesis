import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (80, 400, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "min_vol": (0.3, 1.2, "float"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, min_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    std = log_ratio.rolling(window=z_window, min_periods=z_window).std()

    zscore = (log_ratio - mean) / std.replace(0.0, np.nan)

    # mediana histórica de la desviación, usando solo datos pasados (expanding)
    std_median_hist = std.expanding(min_periods=z_window).median()
    vol_ratio = std / std_median_hist.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["std_median_hist"] = std_median_hist
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max, min_vol):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, min_vol)
    zscore = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = zscore.notna() & vol_ratio.notna()
    vol_ok = vol_ratio >= min_vol

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = zscore.values
    vol_ok_vals = vol_ok.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            # sin dato suficiente: no se puede operar; si hay posición, se mantiene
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

        z = z_vals[i]

        if position == 0:
            if vol_ok_vals[i]:
                if z <= -z_entry:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif z >= z_entry:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_by_z = abs(z) <= z_exit
            exit_by_time = bars_in_pos >= hold_max
            if exit_by_z or exit_by_time:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto