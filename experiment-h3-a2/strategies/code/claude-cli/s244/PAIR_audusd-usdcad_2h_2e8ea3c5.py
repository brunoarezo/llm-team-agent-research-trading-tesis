import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_lb": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "slope_cap": (0.005, 0.08, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, z_lb, z_in, z_out, slope_cap, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a + log_b
    mean = spread.rolling(window=z_lb, min_periods=z_lb).mean()
    std = spread.rolling(window=z_lb, min_periods=z_lb).std()
    std_safe = std.where(std > 0.0)
    zscore = (spread - mean) / std_safe

    mean_lag = mean.shift(z_lb)
    slope = (mean - mean_lag).abs() / mean_lag.abs()
    slope_flat = slope < slope_cap

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["slope"] = slope
    out["slope_flat"] = slope_flat
    return out


def generate_signals(df_a, df_b, z_lb, z_in, z_out, slope_cap, hold_max):
    ind = indicators(df_a, df_b, z_lb, z_in, z_out, slope_cap, hold_max)

    z = ind["zscore"].to_numpy()
    slope_flat = ind["slope_flat"].fillna(False).to_numpy()

    n = len(df_a.index)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        valid = not np.isnan(zi)
        sf = bool(slope_flat[i])

        if position == 0:
            if valid and sf and zi < -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif valid and sf and zi > z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if (valid and zi >= -z_out) or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if (valid and zi <= z_out) or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short