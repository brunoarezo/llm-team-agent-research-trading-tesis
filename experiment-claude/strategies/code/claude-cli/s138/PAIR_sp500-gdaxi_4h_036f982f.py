import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (30, 250, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "min_disp": (0.5, 2.0, "float"),
    "max_hold": (10, 120, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, min_disp, max_hold):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    log_ratio = np.log(close_a / close_b)
    roll_mean = log_ratio.rolling(z_win, min_periods=z_win).mean()
    roll_std = log_ratio.rolling(z_win, min_periods=z_win).std(ddof=0)
    z = (log_ratio - roll_mean) / roll_std

    # mediana histórica de la dispersión, calculada solo con datos pasados/actuales
    disp_median = roll_std.expanding(min_periods=z_win).median()
    disp_ratio = roll_std / disp_median

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "z": z,
            "disp_median": disp_median,
            "disp_ratio": disp_ratio,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, min_disp, max_hold):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, min_disp, max_hold)
    idx = ind.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_corto = pd.Series(False, index=idx)
    exits_corto = pd.Series(False, index=idx)

    z_vals = ind["z"]
    disp_vals = ind["disp_ratio"]

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for t in idx:
        zt = z_vals.loc[t]
        dt = disp_vals.loc[t]

        if pd.isna(zt) or pd.isna(dt):
            continue

        if position == 0:
            if dt >= min_disp and zt <= -z_entry:
                entries_long.loc[t] = True
                position = 1
                bars_held = 0
            elif dt >= min_disp and zt >= z_entry:
                entries_corto.loc[t] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            if abs(zt) <= z_exit or bars_held >= max_hold:
                exits_long.loc[t] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if abs(zt) <= z_exit or bars_held >= max_hold:
                exits_corto.loc[t] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_corto, exits_corto