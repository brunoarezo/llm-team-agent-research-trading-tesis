import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_anchor": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "hold_max": (10, 120, "int"),
    "slope_max": (0.01, 0.3, "float"),
}


def _spread_stats(df_a, df_b, n_anchor):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(window=n_anchor, min_periods=n_anchor).mean()
    std = spread.rolling(window=n_anchor, min_periods=n_anchor).std(ddof=0)
    z = (spread - mean) / std.replace(0.0, np.nan)

    # Pendiente del ajuste lineal de la media móvil del spread sobre las
    # últimas n_anchor barras (usando índices enteros 0..n_anchor-1, causal).
    x = np.arange(n_anchor, dtype=float)
    x_mean = x.mean()
    x_var = ((x - x_mean) ** 2).sum()

    def _slope(window):
        y = window.values
        if np.isnan(y).any():
            return np.nan
        y_mean = y.mean()
        return ((x - x_mean) * (y - y_mean)).sum() / x_var

    slope = spread.rolling(window=n_anchor, min_periods=n_anchor).apply(_slope, raw=False)
    slope_norm = slope.abs() / std.replace(0.0, np.nan)

    return spread, mean, std, z, slope_norm


def indicators(df_a, df_b, n_anchor, entry_z, stop_z, hold_max, slope_max):
    spread, mean, std, z, slope_norm = _spread_stats(df_a, df_b, n_anchor)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean_anchor"] = mean
    out["std_anchor"] = std
    out["z"] = z
    out["slope_norm"] = slope_norm
    out["stationary_ok"] = slope_norm < slope_max
    return out


def generate_signals(df_a, df_b, n_anchor, entry_z, stop_z, hold_max, slope_max):
    spread, mean, std, z, slope_norm = _spread_stats(df_a, df_b, n_anchor)

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    stationary_ok = (slope_norm < slope_max).values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        z_prev = z_vals[i - 1] if i > 0 else np.nan

        if np.isnan(zi):
            continue

        if position == 0:
            can_enter = stationary_ok[i] and not np.isnan(z_prev)
            if can_enter and zi < -entry_z and z_prev >= -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif can_enter and zi > entry_z and z_prev <= entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            crossed_zero = False
            if position == 1 and not np.isnan(z_prev):
                crossed_zero = (z_prev < 0) and (zi >= 0)
            elif position == -1 and not np.isnan(z_prev):
                crossed_zero = (z_prev > 0) and (zi <= 0)

            hit_stop = abs(zi) > stop_z
            timed_out = bars_in_pos >= hold_max

            if crossed_zero or hit_stop or timed_out:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short