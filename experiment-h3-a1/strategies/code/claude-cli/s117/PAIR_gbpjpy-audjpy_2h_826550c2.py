import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (40, 200, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (20, 150, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    mean_a = log_a.rolling(z_win).mean()
    std_a = log_a.rolling(z_win).std()
    mean_b = log_b.rolling(z_win).mean()
    std_b = log_b.rolling(z_win).std()

    std_a_safe = std_a.replace(0.0, np.nan)
    std_b_safe = std_b.replace(0.0, np.nan)

    norm_a = (log_a - mean_a) / std_a_safe
    norm_b = (log_b - mean_b) / std_b_safe

    spread = norm_a - norm_b
    spread_std = spread.rolling(z_win).std().replace(0.0, np.nan)
    z = spread / spread_std

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max)
    z = ind["z"]

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    z_values = z.to_numpy()

    for i in range(len(z_values)):
        zt = z_values[i]
        if np.isnan(zt):
            continue

        if position == 0:
            if zt < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif zt > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                if abs(zt) <= z_exit or bars_held >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if abs(zt) <= z_exit or bars_held >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_held = 0

    return entries_long, exits_long, entries_short, exits_short