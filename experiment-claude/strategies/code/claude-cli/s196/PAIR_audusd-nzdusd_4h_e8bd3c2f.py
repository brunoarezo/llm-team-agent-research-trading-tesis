import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "ratio_asim": (1.0, 4.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, ratio_asim, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a - log_b

    mean_s = s.rolling(ventana, min_periods=ventana).mean()
    std_s = s.rolling(ventana, min_periods=ventana).std(ddof=0)
    std_s_safe = std_s.replace(0.0, np.nan)
    z = (s - mean_s) / std_s_safe

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()
    abs_ret_b_safe = abs_ret_b.replace(0.0, np.nan)

    asym_ratio = abs_ret_a / abs_ret_b_safe
    asym_from_a = (abs_ret_a > (ratio_asim * abs_ret_b)).astype(float)

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["asym_ratio"] = asym_ratio
    out["asym_from_a"] = asym_from_a
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, ratio_asim, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, ratio_asim, hold_max)

    z = ind["z"]
    asym_from_a = ind["asym_from_a"] > 0.5

    raw_long = ((z < -z_entry) & asym_from_a).fillna(False)
    raw_short = ((z > z_entry) & asym_from_a).fillna(False)

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    raw_long_vals = raw_long.values
    raw_short_vals = raw_short.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if position == 0:
            if raw_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_por_reversion = (not np.isnan(zi)) and (abs(zi) < z_exit)
            exit_por_tiempo = bars_in_pos >= hold_max
            if exit_por_reversion or exit_por_tiempo:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short