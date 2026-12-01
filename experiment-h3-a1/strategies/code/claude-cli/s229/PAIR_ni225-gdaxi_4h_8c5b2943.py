import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 40, "int"),
    "vol_window": (40, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_features(df_a, df_b, lookback, vol_window):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(lookback)
    ret_b = log_b - log_b.shift(lookback)

    d = ret_a - ret_b

    mean_d = d.rolling(window=vol_window, min_periods=vol_window).mean()
    std_d = d.rolling(window=vol_window, min_periods=vol_window).std()

    z = (d - mean_d) / std_d.replace(0.0, np.nan)

    median_std = std_d.rolling(window=vol_window, min_periods=vol_window).median()
    activity_ok = std_d > median_std

    out = pd.DataFrame(index=common_idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z
    out["median_std"] = median_std
    out["activity_ok"] = activity_ok
    return out


def indicators(df_a, df_b, lookback, vol_window, entry_z, exit_z, hold_max):
    feats = _spread_features(df_a, df_b, lookback, vol_window)
    return feats


def generate_signals(df_a, df_b, lookback, vol_window, entry_z, exit_z, hold_max):
    feats = _spread_features(df_a, df_b, lookback, vol_window)
    idx = feats.index
    n = len(idx)

    z = feats["z"].to_numpy()
    activity_ok = feats["activity_ok"].to_numpy(dtype=bool)
    valid = ~np.isnan(z)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        zi = z[i]

        if position == 0:
            if activity_ok[i] and zi < -entry_z:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif activity_ok[i] and zi > entry_z:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -exit_z or bars_in_pos >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= exit_z or bars_in_pos >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short