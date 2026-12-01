import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute_core(df_a, df_b, ma_window):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    ma = log_ratio.rolling(window=ma_window, min_periods=ma_window).mean()
    std = log_ratio.rolling(window=ma_window, min_periods=ma_window).std()
    zscore = (log_ratio - ma) / std.replace(0, np.nan)
    return log_ratio, ma, std, zscore


def indicators(df_a, df_b, ma_window, z_entry, z_exit, hold_max):
    log_ratio, ma, std, zscore = _compute_core(df_a, df_b, ma_window)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["ma"] = ma
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ma_window, z_entry, z_exit, hold_max):
    _, _, _, zscore = _compute_core(df_a, df_b, ma_window)

    n = len(zscore)
    entries_long = pd.Series(False, index=zscore.index)
    exits_long = pd.Series(False, index=zscore.index)
    entries_short = pd.Series(False, index=zscore.index)
    exits_short = pd.Series(False, index=zscore.index)

    z_vals = zscore.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_trade = 0

    for i in range(n):
        z = z_vals[i]
        if np.isnan(z):
            bars_in_trade = bars_in_trade + 1 if position != 0 else 0
            continue

        if position == 0:
            if z < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif z > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if z > -z_exit or bars_in_trade >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if z < z_exit or bars_in_trade >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short