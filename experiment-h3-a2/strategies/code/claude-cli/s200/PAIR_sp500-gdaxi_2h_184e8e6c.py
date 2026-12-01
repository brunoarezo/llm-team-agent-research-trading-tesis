import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_z": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.2, 1.5, "float"),
    "disp_window": (20, 200, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, lookback_z, z_entry, z_exit, disp_window, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_ratio = np.log(close_a) - np.log(close_b)
    log_ratio = log_ratio.reindex(df_a.index)

    mean = log_ratio.rolling(lookback_z, min_periods=lookback_z).mean()
    std = log_ratio.rolling(lookback_z, min_periods=lookback_z).std()
    std_safe = std.replace(0.0, np.nan)
    zscore = (log_ratio - mean) / std_safe

    std_median = std.rolling(disp_window, min_periods=disp_window).median()
    wide_dispersion = std > std_median

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "std_median": std_median,
            "wide_dispersion": wide_dispersion,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback_z, z_entry, z_exit, disp_window, hold_max):
    ind = indicators(df_a, df_b, lookback_z, z_entry, z_exit, disp_window, hold_max)

    zscore_arr = np.array(ind["zscore"].to_numpy(), dtype=float, copy=True)
    disp_arr = np.array(ind["wide_dispersion"].to_numpy(), dtype=bool, copy=True)

    n = len(zscore_arr)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_since_entry = 0

    for i in range(n):
        z = zscore_arr[i]
        disp = disp_arr[i]

        if np.isnan(z):
            continue

        if position == 0:
            if disp and z < -z_entry:
                position = 1
                bars_since_entry = 0
                entries_long[i] = True
            elif disp and z > z_entry:
                position = -1
                bars_since_entry = 0
                entries_short[i] = True
        else:
            bars_since_entry += 1
            if position == 1:
                if z >= -z_exit or bars_since_entry >= hold_max:
                    exits_long[i] = True
                    position = 0
                    bars_since_entry = 0
            elif position == -1:
                if z <= z_exit or bars_since_entry >= hold_max:
                    exits_short[i] = True
                    position = 0
                    bars_since_entry = 0

    idx = df_a.index
    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto