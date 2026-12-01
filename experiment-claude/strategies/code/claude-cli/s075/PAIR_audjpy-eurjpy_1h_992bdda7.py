import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_spread = np.log(close_a) - np.log(close_b)
    spread_mean = log_spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = log_spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    zscore = (log_spread - spread_mean) / spread_std.replace(0.0, np.nan)

    disp_window = ventana * 4
    std_median = spread_std.rolling(disp_window, min_periods=disp_window).median()
    dispersion_ok = (spread_std > std_median).astype(float)

    return pd.DataFrame(
        {
            "log_spread": log_spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "std_median": std_median,
            "dispersion_ok": dispersion_ok,
        },
        index=idx,
    )


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    return _spread_stats(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    stats = _spread_stats(df_a, df_b, ventana)
    idx = stats.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = stats["zscore"].values
    disp_vals = stats["dispersion_ok"].values

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_pos = -1

    for i in range(len(idx)):
        z = z_vals[i]
        disp = disp_vals[i]

        if math.isnan(z) or math.isnan(disp):
            continue

        if state == 0:
            if z <= -entry_z and disp > 0.5:
                entries_long.iloc[i] = True
                state = 1
                entry_pos = i
            elif z >= entry_z and disp > 0.5:
                entries_short.iloc[i] = True
                state = -1
                entry_pos = i

        elif state == 1:
            bars_held = i - entry_pos
            if abs(z) <= exit_z or bars_held >= hold_max or z <= -stop_z:
                exits_long.iloc[i] = True
                state = 0
                entry_pos = -1

        elif state == -1:
            bars_held = i - entry_pos
            if abs(z) <= exit_z or bars_held >= hold_max or z >= stop_z:
                exits_short.iloc[i] = True
                state = 0
                entry_pos = -1

    return entries_long, exits_long, entries_short, exits_short