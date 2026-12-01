import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mean": (20, 80, "int"),
    "n_long": (200, 600, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.2, 1.2, "float"),
    "vol_ratio_max": (0.6, 1.4, "float"),
}


def _spread_stats(df_a, df_b, n_mean, n_long):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean_short = spread.rolling(n_mean, min_periods=n_mean).mean()
    std_short = spread.rolling(n_mean, min_periods=n_mean).std()
    std_long = spread.rolling(n_long, min_periods=n_long).std()

    z = (spread - mean_short) / std_short.replace(0, np.nan)
    vol_ratio = std_short / std_long.replace(0, np.nan)

    return spread, mean_short, std_short, std_long, z, vol_ratio


def indicators(df_a, df_b, n_mean, n_long, z_in, z_out, vol_ratio_max):
    spread, mean_short, std_short, std_long, z, vol_ratio = _spread_stats(
        df_a, df_b, n_mean, n_long
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean_short"] = mean_short
    out["std_short"] = std_short
    out["std_long"] = std_long
    out["z"] = z
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, n_mean, n_long, z_in, z_out, vol_ratio_max):
    z_stop = z_in + (z_in - z_out)
    hold_max = 14

    spread, mean_short, std_short, std_long, z, vol_ratio = _spread_stats(
        df_a, df_b, n_mean, n_long
    )

    n = len(df_a)
    long_entries = pd.Series(False, index=df_a.index)
    long_exits = pd.Series(False, index=df_a.index)
    short_entries = pd.Series(False, index=df_a.index)
    short_exits = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    vol_vals = vol_ratio.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi) or np.isnan(vi):
            continue

        if position == 0:
            valid_regime = vi < vol_ratio_max
            if valid_regime and zi < -z_in:
                position = 1
                bars_in_pos = 0
                long_entries.iloc[i] = True
            elif valid_regime and zi > z_in:
                position = -1
                bars_in_pos = 0
                short_entries.iloc[i] = True
        elif position == 1:
            bars_in_pos += 1
            if zi > -z_out or abs(zi) > z_stop or bars_in_pos >= hold_max:
                long_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi < z_out or abs(zi) > z_stop or bars_in_pos >= hold_max:
                short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits