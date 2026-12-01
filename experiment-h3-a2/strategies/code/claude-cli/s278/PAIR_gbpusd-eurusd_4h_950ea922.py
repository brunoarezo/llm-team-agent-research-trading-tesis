import numpy as np
import pandas as pd

PARAM_SPACE = {
    "beta": (0.5, 1.5, "float"),
    "z_window": (150, 400, "int"),
    "z_entry": (1.2, 3.0, "float"),
    "z_exit": (0.2, 1.2, "float"),
    "hold_max": (10, 90, "int"),
}


def _spread_and_z(df_a, df_b, beta, z_window):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - beta * log_b
    mean = spread.rolling(z_window, min_periods=z_window).mean()
    std = spread.rolling(z_window, min_periods=z_window).std()
    z = (spread - mean) / std.replace(0.0, np.nan)
    return spread, mean, std, z


def indicators(df_a, df_b, beta, z_window, z_entry, z_exit, hold_max):
    spread, mean, std, z = _spread_and_z(df_a, df_b, beta, z_window)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, beta, z_window, z_entry, z_exit, hold_max):
    _, _, _, z = _spread_and_z(df_a, df_b, beta, z_window)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if position == 0:
            if np.isfinite(zi):
                if zi <= -z_entry:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi >= z_entry:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            time_stop = bars_in_pos >= hold_max
            mean_revert = np.isfinite(zi) and abs(zi) <= z_exit

            if position == 1 and (mean_revert or time_stop):
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (mean_revert or time_stop):
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short