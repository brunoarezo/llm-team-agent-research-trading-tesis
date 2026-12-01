import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "disp_mult": (0.5, 2.0, "float"),
    "disp_n": (50, 400, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, disp_mult, disp_n, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_ratio = np.log(close_a / close_b)

    roll_mean = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    roll_std = log_ratio.rolling(window=z_n, min_periods=z_n).std()

    z = (log_ratio - roll_mean) / roll_std
    z = z.replace([np.inf, -np.inf], np.nan)

    disp_baseline = roll_std.rolling(window=disp_n, min_periods=disp_n).median()

    regime_ok = (roll_std < disp_mult * disp_baseline) & roll_std.notna() & disp_baseline.notna()

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "z": z,
            "disp_baseline": disp_baseline,
            "regime_ok": regime_ok,
        },
        index=log_ratio.index,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entry, disp_mult, disp_n, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, disp_mult, disp_n, hold_max)
    z = ind["z"]
    regime_ok = ind["regime_ok"]

    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    regime_vals = regime_ok.to_numpy()

    pos = 0
    entry_bar = -1

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if pos == 0:
            if regime_vals[i] and zi < -z_entry:
                pos = 1
                entry_bar = i
                entries_long.iloc[i] = True
            elif regime_vals[i] and zi > z_entry:
                pos = -1
                entry_bar = i
                entries_short.iloc[i] = True
        elif pos == 1:
            bars_held = i - entry_bar
            if zi >= 0.0 or bars_held >= hold_max:
                exits_long.iloc[i] = True
                pos = 0
                entry_bar = -1
        elif pos == -1:
            bars_held = i - entry_bar
            if zi <= 0.0 or bars_held >= hold_max:
                exits_short.iloc[i] = True
                pos = 0
                entry_bar = -1

    return entries_long, exits_long, entries_short, exits_short