import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "win_n": (50, 300, "int"),      # ventana de media/desviación del z-score (ancla larga)
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada del z-score
    "z_out": (0.0, 1.5, "float"),   # umbral de salida del z-score (banda de cierre)
    "vol_n": (20, 150, "int"),      # ventana para la mediana de la desviación (filtro de compresión)
    "hold_max": (10, 80, "int"),    # barras máximas en posición antes de forzar el cierre
}


def indicators(df_a, df_b, win_n, z_in, z_out, vol_n, hold_max):
    # df_a = usdjpy, df_b = usdchf
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(win_n, min_periods=win_n).mean()
    std = log_ratio.rolling(win_n, min_periods=win_n).std()

    std_safe = std.where(std > 0)
    zscore = (log_ratio - mean) / std_safe

    vol_median = std.rolling(vol_n, min_periods=vol_n).median()
    vol_ok = (std > vol_median)
    vol_ok = vol_ok.fillna(False)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["vol_median"] = vol_median
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, win_n, z_in, z_out, vol_n, hold_max):
    ind = indicators(df_a, df_b, win_n, z_in, z_out, vol_n, hold_max)

    z = ind["zscore"]
    vol_ok = ind["vol_ok"]

    n = len(z)
    z_vals = z.values
    vol_vals = vol_ok.values

    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = bool(vol_vals[i])

        if math.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if vi and zi <= -z_in:
                long_entry[i] = True
                position = 1
                bars_in_pos = 0
            elif vi and zi >= z_in:
                short_entry[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_out or bars_in_pos >= hold_max:
                long_exit[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_out or bars_in_pos >= hold_max:
                short_exit[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(long_entry, index=z.index)
    exits_long = pd.Series(long_exit, index=z.index)
    entries_short = pd.Series(short_entry, index=z.index)
    exits_short = pd.Series(short_exit, index=z.index)

    return entries_long, exits_long, entries_short, exits_short