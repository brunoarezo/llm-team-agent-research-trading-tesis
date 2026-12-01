import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "disp_max": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, disp_max, hold_max):
    lookback = int(lookback)
    hold_max = int(hold_max)

    idx = df_a.index.union(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_ratio = np.log(close_a / close_b)
    mean_log_ratio = log_ratio.rolling(window=lookback, min_periods=lookback).mean()
    std_log_ratio = log_ratio.rolling(window=lookback, min_periods=lookback).std()
    zscore = (log_ratio - mean_log_ratio) / std_log_ratio

    disp_window = 4 * lookback
    std_median = std_log_ratio.rolling(window=disp_window, min_periods=disp_window).median()
    disp_ratio = std_log_ratio / std_median

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["mean_log_ratio"] = mean_log_ratio
    out["std_log_ratio"] = std_log_ratio
    out["zscore"] = zscore
    out["std_median_log_ratio"] = std_median
    out["disp_ratio"] = disp_ratio
    out["entry_z_threshold"] = float(entry_z)
    out["exit_z_threshold"] = float(exit_z)
    out["disp_max_threshold"] = float(disp_max)
    out["hold_max_bars"] = float(hold_max)
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, disp_max, hold_max):
    lookback = int(lookback)
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, disp_max, hold_max)
    idx = ind.index
    n = len(idx)

    # Copiamos explícitamente a arrays de numpy escribibles: los arrays que
    # provienen directamente de operaciones rolling/reindex de pandas pueden
    # devolverse como vistas de solo lectura.
    z = np.asarray(ind["zscore"].to_numpy(), dtype=float).copy()
    disp_ratio = np.asarray(ind["disp_ratio"].to_numpy(), dtype=float).copy()

    valid = ~np.isnan(z) & ~np.isnan(disp_ratio)

    raw_long_cond = np.zeros(n, dtype=bool)
    raw_short_cond = np.zeros(n, dtype=bool)
    raw_long_cond[valid] = (z[valid] < -entry_z) & (disp_ratio[valid] <= disp_max)
    raw_short_cond[valid] = (z[valid] > entry_z) & (disp_ratio[valid] <= disp_max)

    exit_cond = np.zeros(n, dtype=bool)
    z_valid_abs = np.full(n, np.inf)
    z_valid_abs[valid] = np.abs(z[valid])
    exit_cond = z_valid_abs < exit_z

    entries_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        if position == 0:
            if raw_long_cond[i]:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif raw_short_cond[i]:
                entries_short[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if exit_cond[i] or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if exit_cond[i] or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                bars_held = 0

    entries_long_s = pd.Series(entries_long, index=idx, name="entries_long")
    exits_long_s = pd.Series(exits_long, index=idx, name="exits_long")
    entries_short_s = pd.Series(entries_short, index=idx, name="entries_short")
    exits_short_s = pd.Series(exits_short, index=idx, name="exits_short")

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s